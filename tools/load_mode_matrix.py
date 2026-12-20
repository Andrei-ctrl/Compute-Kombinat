#!/usr/bin/env python3
"""Offline Qwen3.5-35B-A3B load-mode experiment planner and dry-run check.

This tool is intentionally offline: it never launches llama-server, never
contacts a dashboard or RPC worker, and never changes live services. It prints
a controlled load-mode matrix (auto/mmap/dio/none) with safety and restore
requirements, and can validate a Qwen3.5 preview/admission dry-run against a
saved device-telemetry fixture or an explicit JSON device list.

Example commands:
  python3 tools/load_mode_matrix.py
  python3 tools/load_mode_matrix.py --tensor-split 4,10,4,31
  python3 tools/load_mode_matrix.py --markdown
  python3 tools/load_mode_matrix.py --check-preview \
      --model /path/to/Qwen_Qwen3.5-35B-A3B-Q3_K_M.gguf
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parent.parent
DASHBOARD = ROOT / "cluster-dashboard"

MODEL_ID = "qwen3.5-35b-a3b-q3_k_m"
MODEL_NAME = "Qwen3.5 35B A3B Q3_K_M"
MODEL_FILENAME = "Qwen_Qwen3.5-35B-A3B-Q3_K_M.gguf"
MODEL_PATH_HINT = f"/var/lib/compute-kombinat/models/{MODEL_FILENAME}"

ALLOWED_LOAD_MODES: tuple[str, ...] = ("auto", "mmap", "dio", "none")
REFUSED_LOAD_MODES: tuple[str, ...] = ("mlock", "mmap+mlock")
DEFAULT_LOCAL_RPC_ENDPOINT = "127.0.0.1:50053"
DEFAULT_CTX = 2048
DEFAULT_SCHEDULE_MODE = "balanced"
VALID_SCHEDULE_MODES = frozenset({"fastest", "max_capacity", "balanced", "all_workers"})

# Fixture copied from the saved Qwen3.5 device snapshot in
# cluster-dashboard/test_memory_planning_integration.py. It is used only for
# offline preview/admission dry-runs; it is not live telemetry.
SAVED_QWEN35_DEVICES: tuple[dict[str, Any], ...] = (
    {
        "id": "RPC0",
        "endpoint": "192.168.250.3:50052",
        "total_mib": 2047,
        "free_mib": 1605,
        "kind": "gpu",
        "device_key": "192.168.250.3:50052|gpu",
    },
    {
        "id": "RPC1",
        "endpoint": "192.168.250.3:50052",
        "total_mib": 16269,
        "free_mib": 4826,
        "kind": "pc-cpu",
        "device_key": "192.168.250.3:50052|cpu",
    },
    {
        "id": "RPC2",
        "endpoint": "127.0.0.1:50053",
        "total_mib": 2294,
        "free_mib": 2223,
        "kind": "server-gpu",
        "device_key": "127.0.0.1:50053|gpu",
    },
    {
        "id": "RPC3",
        "endpoint": "127.0.0.1:50053",
        "total_mib": 15880,
        "free_mib": 14123.125,
        "kind": "server-cpu",
        "device_key": "127.0.0.1:50053|cpu",
    },
)

SAFETY_REQUIREMENTS: tuple[str, ...] = (
    "Offline planning only: this tool never launches llama-server, deploys a model, "
    "or edits live services.",
    "Require an operator maintenance window and snapshot the healthy stories15M "
    "deployment, environment file, and diagnostics directory before any cell.",
    "Use only local loopback RPC endpoints (127.0.0.1:50053) and the server-only "
    "launch profile; reject remote, Tailscale, PC, and mobile peers.",
    "Allow only --load-mode auto, mmap, dio, none. Refuse mlock and mmap+mlock so "
    "the coordinator cannot pin the full 35B model in host RAM.",
    "Keep MoE cache disabled for every cell (no --moe-cache-* flags) so only the "
    "load mode varies.",
    "Apply one fixed, preview-derived optimized tensor split for every cell; do not "
    "re-optimize per load mode.",
    "Run one cell at a time with a bounded load timeout and diagnostics session; "
    "abort on load failure, memory pressure, or worker loss.",
    "Capture exit_report.json (peak RSS/HWM and stage durations), runtime placement "
    "evidence, /health, and one completion. Do not promote benchmark results.",
    "Restore the original environment and reload the known-good stories15M model on "
    "failure or after the matrix, then verify runtime_verified placement and canary.",
)

RESTORE_REQUIREMENTS: tuple[str, ...] = (
    "Remove LLAMA_LOAD_MODE, COMPUTE_KOMBINAT_SAFE_RUNTIME, and "
    "COMPUTE_KOMBINAT_SAFE_TENSOR_SPLIT from the live environment after the matrix.",
    "Restore COMPUTE_KOMBINAT_LAUNCH_PROFILE, SERVER_ENDPOINT, LAN_RPC_ENDPOINTS, "
    "RPC_ENDPOINTS, and SCHEDULE_MODE to their pre-run snapshot values.",
    "Unload any failed Qwen3.5 coordinator before restoring the known-good model.",
    "Reload stories15M from the saved deployment identity, confirm /health 200, one "
    "completion, runtime_verified placement, and a fresh diagnostic session.",
)

METRICS_TO_CAPTURE: tuple[str, ...] = (
    "llama-server exit code / failure stage",
    "peak_working_set_bytes and Linux VmRSS/VmHWM samples",
    "stage_durations_ms: metadata, tensors, context, model_loaded",
    "load_mode from runtime flags and llama.cpp log (load_mode = ...)",
    "resolved tensor_split and per-device runtime placement evidence",
    "time to /health 200 and one short completion latency",
    "worker RAM/VRAM before and after load",
)


class PlanError(ValueError):
    """Invalid offline experiment-plan input."""


def validate_load_mode(mode: Any) -> str:
    """Return a canonical allowed b13501 load mode or raise ``PlanError``."""
    if not isinstance(mode, str) or not mode.strip():
        raise PlanError("load mode must be one of auto, mmap, dio, none")
    normalized = mode.strip().lower()
    if normalized in REFUSED_LOAD_MODES:
        raise PlanError(
            f"load mode {normalized!r} is refused by default because it pins the "
            "coordinator model in host memory"
        )
    if normalized not in ALLOWED_LOAD_MODES:
        raise PlanError(
            f"unsupported load mode {mode!r}; allowed values: "
            + ", ".join(ALLOWED_LOAD_MODES)
        )
    return normalized


def _is_loopback_host(host: str) -> bool:
    text = host.strip().strip("[]").lower()
    if not text:
        return False
    if text == "localhost":
        return True
    try:
        return ipaddress.ip_address(text).is_loopback
    except ValueError:
        return False


def validate_local_only_endpoint(endpoint: Any) -> str:
    """Validate one ``host:port`` endpoint is a parseable loopback address."""
    if not isinstance(endpoint, str) or not endpoint.strip():
        raise PlanError("local RPC endpoint must look like 127.0.0.1:50053")
    raw = endpoint.strip()
    host, sep, port_text = raw.rpartition(":")
    if not sep or not host or not port_text.isdigit():
        raise PlanError(f"invalid RPC endpoint: {raw!r}")
    port = int(port_text)
    if not 1 <= port <= 65535:
        raise PlanError(f"invalid RPC endpoint port: {raw!r}")
    if not _is_loopback_host(host):
        raise PlanError(
            f"local-only experiment requires a loopback RPC endpoint; refusing {raw!r}"
        )
    return raw


def validate_tensor_split(value: Any) -> str | None:
    """Validate an optional comma-separated positive integer tensor split."""
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise PlanError("tensor split must be comma-separated positive integers")
    parts = [part.strip() for part in value.split(",")]
    if not parts or any(not part.isdigit() or int(part) <= 0 for part in parts):
        raise PlanError("tensor split must be comma-separated positive integers")
    return ",".join(str(int(part)) for part in parts)


def validate_schedule_mode(value: Any) -> str:
    normalized = str(value or "").strip().lower()
    if normalized not in VALID_SCHEDULE_MODES:
        raise PlanError(
            "schedule mode must be one of " + ", ".join(sorted(VALID_SCHEDULE_MODES))
        )
    return normalized


def build_matrix_plan(
    *,
    tensor_split: str | None = None,
    local_rpc_endpoint: str = DEFAULT_LOCAL_RPC_ENDPOINT,
    model_path: str = MODEL_PATH_HINT,
    ctx: int = DEFAULT_CTX,
    schedule_mode: str = DEFAULT_SCHEDULE_MODE,
) -> dict[str, Any]:
    """Return the offline auto/mmap/dio/none experiment plan; never executes."""
    endpoint = validate_local_only_endpoint(local_rpc_endpoint)
    split = validate_tensor_split(tensor_split)
    schedule = validate_schedule_mode(schedule_mode)
    if isinstance(ctx, bool) or not isinstance(ctx, int) or ctx <= 0:
        raise PlanError("context must be a positive integer")

    base_env: dict[str, str] = {
        "COMPUTE_KOMBINAT_SAFE_RUNTIME": "1",
        "COMPUTE_KOMBINAT_LAUNCH_PROFILE": "server-only",
        "SERVER_ENDPOINT": endpoint,
        "LAN_RPC_ENDPOINTS": endpoint,
        "RPC_ENDPOINTS": endpoint,
        "SCHEDULE_MODE": schedule,
    }
    if split is not None:
        base_env["COMPUTE_KOMBINAT_SAFE_TENSOR_SPLIT"] = split

    cells: list[dict[str, Any]] = []
    for index, mode in enumerate(ALLOWED_LOAD_MODES, start=1):
        canonical = validate_load_mode(mode)
        cells.append(
            {
                "id": f"LM{index}-{canonical.upper()}",
                "load_mode": canonical,
                "env": {**base_env, "LLAMA_LOAD_MODE": canonical},
                "expected_runtime_args": [
                    "-fa",
                    "off",
                    "--no-warmup",
                    "--load-mode",
                    canonical,
                    "--fit",
                    "off",
                ],
                "cache": {
                    "enabled": False,
                    "forbidden_flags": ["--moe-cache-mib", "--moe-cache-cpu-share", "--moe-cache-fit"],
                },
                "rpc_scope": "local-only",
                "rpc_endpoint": endpoint,
                "optimized_tensor_split": split,
            }
        )

    return {
        "schema_version": 1,
        "offline_only": True,
        "executes_live_loads": False,
        "model": {
            "id": MODEL_ID,
            "name": MODEL_NAME,
            "filename": MODEL_FILENAME,
            "path_hint": model_path,
        },
        "matrix": {
            "fixed": {
                "context": ctx,
                "launch_profile": "server-only",
                "rpc_scope": "local-only",
                "rpc_endpoint": endpoint,
                "schedule_mode": schedule,
                "cache": "off",
                "optimized_tensor_split": split,
                "optimized_split_status": "provided"
                if split is not None
                else "requires_preview_override",
                "allowed_load_modes": list(ALLOWED_LOAD_MODES),
                "refused_load_modes": list(REFUSED_LOAD_MODES),
                "base_env": base_env,
            },
            "cells": cells,
        },
        "safety_requirements": list(SAFETY_REQUIREMENTS),
        "restore_requirements": list(RESTORE_REQUIREMENTS),
        "metrics_to_capture": list(METRICS_TO_CAPTURE),
    }


def _summarize_preview(preview: Mapping[str, Any], mode: str) -> dict[str, Any]:
    plan = preview.get("plan") if isinstance(preview.get("plan"), Mapping) else {}
    model = preview.get("model") if isinstance(preview.get("model"), Mapping) else {}
    rows = plan.get("predicted_devices") or plan.get("devices") or []
    return {
        "ok": bool(preview.get("ok")),
        "mode": preview.get("mode") or mode,
        "architecture": model.get("architecture"),
        "n_layers": plan.get("n_layers"),
        "transformer_blocks": plan.get("transformer_blocks"),
        "prediction_blocks": plan.get("prediction_blocks"),
        "prediction_layers": plan.get("prediction_layers"),
        "total_weight_mib": plan.get("total_weight_mib"),
        "tensor_split": plan.get("tensor_split"),
        "predicted_devices": [
            {
                "id": row.get("id"),
                "endpoint": row.get("endpoint"),
                "kind": row.get("kind"),
                "layers": row.get("layers"),
                "layer_range": row.get("layer_range"),
                "split": row.get("split"),
            }
            for row in rows
            if isinstance(row, Mapping)
        ],
    }


def check_preview_admission(
    model_path: str | Path,
    rpc_devices: Sequence[Mapping[str, Any]] | None = None,
    *,
    ctx: int = DEFAULT_CTX,
    mode: str = DEFAULT_SCHEDULE_MODE,
    coordinator_memory: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run an offline Qwen3.5 preview + launch-admission dry-run.

    No dashboard, worker, or llama-server process is contacted. Device telemetry
    must be supplied as fixtures or a saved snapshot.
    """
    if str(DASHBOARD) not in sys.path:
        sys.path.insert(0, str(DASHBOARD))
    import distributed  # noqa: PLC0415
    import memory_admission  # noqa: PLC0415

    path = Path(model_path)
    devices = [
        dict(row)
        for row in (rpc_devices if rpc_devices is not None else SAVED_QWEN35_DEVICES)
        if isinstance(row, Mapping)
    ]
    if not devices:
        return {"ok": False, "offline_only": True, "stage": "input", "error": "no devices supplied"}
    resolved_mode = validate_schedule_mode(mode)
    coord_memory = dict(
        coordinator_memory
        or {
            "available_mib": 4096,
            "total_mib": 32768,
            "source": "offline_fixture",
        }
    )
    preview = distributed.build_placement_preview(
        path,
        rpc_devices=devices,
        mode=resolved_mode,
        ctx=ctx,
        coordinator_memory=coord_memory,
    )
    if not isinstance(preview, Mapping):
        return {
            "ok": False,
            "offline_only": True,
            "stage": "preview",
            "error": "placement preview did not return an object",
        }
    preview_summary = _summarize_preview(preview, resolved_mode)
    if not preview.get("ok") or preview.get("error"):
        return {
            "ok": False,
            "offline_only": True,
            "stage": "preview",
            "error": preview.get("error") or "placement preview failed",
            "preview": preview_summary,
        }
    plan = preview.get("plan")
    if not isinstance(plan, Mapping) or not isinstance(plan.get("predicted_devices"), list):
        return {
            "ok": False,
            "offline_only": True,
            "stage": "preview",
            "error": "placement preview is missing a predicted device plan",
            "preview": preview_summary,
        }
    try:
        plan_obj, _split, _persistent_ids, rows = distributed._prepare_launch_plan_rows(
            [dict(row) for row in plan["predicted_devices"]],
            ctx=ctx,
            model_path=path,
            tensor_split=plan.get("tensor_split"),
            placement=dict(plan),
            schedule_mode=resolved_mode,
        )
        argv, command_plan = distributed._compile_launch_plan_command(
            plan_obj,
            server_binary=Path("llama-server"),
            model_path=path,
            ctx=ctx,
        )
    except Exception as exc:  # noqa: BLE001 - return structured offline failure
        return {
            "ok": False,
            "offline_only": True,
            "stage": "command",
            "error": str(exc),
            "preview": preview_summary,
        }
    try:
        admission = memory_admission.validate_launch_admission(
            argv=argv,
            devices=rows,
            placement=dict(plan),
            model_path=path,
            ctx=ctx,
            coordinator_memory=coord_memory,
        )
    except memory_admission.AdmissionError as exc:
        return {
            "ok": False,
            "offline_only": True,
            "stage": "admission",
            "error": str(exc),
            "code": getattr(exc, "code", None),
            "deficits": getattr(exc, "deficits", None),
            "preview": preview_summary,
            "command": {
                "argv": [str(item) for item in argv],
                "tensor_split": getattr(command_plan, "tensor_split", None),
            },
        }
    return {
        "ok": True,
        "offline_only": True,
        "model": str(path),
        "devices_source": "provided"
        if rpc_devices is not None
        else "saved_qwen35_fixture",
        "preview": preview_summary,
        "command": {
            "argv": [str(item) for item in argv],
            "tensor_split": getattr(command_plan, "tensor_split", None),
            "runtime_device_ids": list(getattr(command_plan, "runtime_device_ids", ()) or ()),
        },
        "admission": {
            "ok": bool(admission.get("ok")),
            "kv_mib": admission.get("kv_mib"),
            "prediction": admission.get("prediction"),
            "totals": admission.get("totals"),
            "command": admission.get("command"),
        },
    }


def _render_markdown(plan: Mapping[str, Any]) -> str:
    model = plan.get("model") or {}
    matrix = plan.get("matrix") or {}
    fixed = matrix.get("fixed") or {}
    lines = [
        f"# Offline load-mode matrix — {model.get('name')}",
        "",
        f"- Model: `{model.get('filename')}` ({model.get('id')})",
        f"- Offline only: `{plan.get('offline_only')}`; executes live loads: "
        f"`{plan.get('executes_live_loads')}`",
        f"- Context: {fixed.get('context')}; launch profile: `{fixed.get('launch_profile')}`",
        f"- RPC scope: `{fixed.get('rpc_scope')}` at `{fixed.get('rpc_endpoint')}`",
        f"- Cache: `{fixed.get('cache')}`; schedule mode: `{fixed.get('schedule_mode')}`",
        f"- Optimized tensor split: `{fixed.get('optimized_tensor_split')}` "
        f"({fixed.get('optimized_split_status')})",
        "",
        "## Cells",
        "",
        "| Cell | Load mode | Env override | Expected runtime args |",
        "|---|---|---|---|",
    ]
    for cell in matrix.get("cells") or []:
        cells_env = " ".join(
            f"{key}={value}"
            for key, value in (cell.get("env") or {}).items()
            if key not in fixed.get("base_env", {}) or key == "LLAMA_LOAD_MODE"
        )
        args = " ".join(str(item) for item in (cell.get("expected_runtime_args") or []))
        lines.append(
            f"| {cell.get('id')} | {cell.get('load_mode')} | `{cells_env}` | `{args}` |"
        )
    lines.extend(["", "## Safety requirements", ""])
    lines.extend(f"- {item}" for item in plan.get("safety_requirements") or [])
    lines.extend(["", "## Restore requirements", ""])
    lines.extend(f"- {item}" for item in plan.get("restore_requirements") or [])
    lines.extend(["", "## Metrics to capture", ""])
    lines.extend(f"- {item}" for item in plan.get("metrics_to_capture") or [])
    return "\n".join(lines) + "\n"


def _load_devices(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, Mapping):
        for key in ("rpc", "devices", "rpc_devices"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
    if not isinstance(data, list):
        raise PlanError("devices JSON must be a list or contain an rpc/devices list")
    return [dict(row) for row in data if isinstance(row, Mapping)]


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline Qwen3.5 load-mode experiment planner (never runs live loads)."
    )
    parser.add_argument("--tensor-split", help="preview-derived optimized comma-separated split")
    parser.add_argument("--local-rpc-endpoint", default=DEFAULT_LOCAL_RPC_ENDPOINT)
    parser.add_argument("--model", default=MODEL_PATH_HINT)
    parser.add_argument("--ctx", type=int, default=DEFAULT_CTX)
    parser.add_argument("--schedule-mode", default=DEFAULT_SCHEDULE_MODE)
    parser.add_argument("--markdown", action="store_true", help="render a Markdown plan")
    parser.add_argument(
        "--check-preview",
        action="store_true",
        help="run an offline preview/admission dry-run instead of printing the matrix",
    )
    parser.add_argument(
        "--devices-json",
        help="saved device telemetry JSON for --check-preview (defaults to fixture)",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.check_preview:
            devices = _load_devices(Path(args.devices_json)) if args.devices_json else None
            result = check_preview_admission(
                args.model,
                devices,
                ctx=args.ctx,
                mode=args.schedule_mode,
            )
            print(json.dumps(result, indent=2, sort_keys=True, default=str))
            return 0 if result.get("ok") else 1
        plan = build_matrix_plan(
            tensor_split=args.tensor_split,
            local_rpc_endpoint=args.local_rpc_endpoint,
            model_path=args.model,
            ctx=args.ctx,
            schedule_mode=args.schedule_mode,
        )
    except PlanError as exc:
        parser.error(str(exc))
        return 2
    if args.markdown:
        print(_render_markdown(plan), end="")
    else:
        print(json.dumps(plan, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
