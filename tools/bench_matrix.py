#!/usr/bin/env python3
"""Stage B matrix runner — B1–B10 configuration orchestration (INFERENCE_PLAN §3).

Constant workload flags (all cells):
  model Q4_K_M (qwen2.5-14b-instruct-q4_k_m), ctx 2048, -b 128, -ub 64, -np 1

Experimental decode targets (tok/s) — comparison markers only, not promotion gates:
  2 tok/s — floor / light-chat viability
  3 tok/s — interactive target
  5 tok/s — stretch experimental goal

Each live run records (best-effort where noted): load time, prefill, decode,
TTFT from streaming, wall/E2E, RAM/VRAM peaks, network, temps, actual layer
alloc, errors/restarts. Results go through benchmark_db; rank via median E2E
at matched output length (TTFT ranked separately).

Invoke:
  python tools/bench_matrix.py --dry-run
  python tools/bench_matrix.py --dry-run --only B7
  python tools/bench_matrix.py --only B1 --prepare-config operator.json \
      --prepare-adapter adapter:create \
      --allow-config-mutations --allow-live-inference
  python tools/bench_matrix.py --list
  python tools/bench_matrix.py --rank --model-hash <hash> --output-tokens 128

Do not invent device_profiles.layer_ms; invalidate profiles after changes and
re-measure. This harness does not edit distributed.py / server.py.
"""

from __future__ import annotations

import argparse

import importlib
import json
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
DASHBOARD = ROOT / "cluster-dashboard"
TOOLS = ROOT / "tools"
sys.path.insert(0, str(DASHBOARD))
sys.path.insert(0, str(TOOLS))

import benchmark_db  # noqa: E402
import schedule_profiles as stage_f_profiles  # noqa: E402
from stage_a_common import extract_delta_text, iter_sse_chunks  # noqa: E402
from http_support import dashboard_ssl_context  # noqa: E402

# ---------------------------------------------------------------------------
# Experimental targets (documented; not hard gates)
# ---------------------------------------------------------------------------
# 2 / 3 / 5 tok/s experimental decode markers for Stage B comparison reports.
EXPERIMENTAL_TOK_S_TARGETS: tuple[float, float, float] = (2.0, 3.0, 5.0)

# Frozen matrix constants (INFERENCE_PLAN §3).
MATRIX_CONSTANTS: dict[str, Any] = {
    "model_id": "qwen2.5-14b-instruct-q4_k_m",
    "quant": "Q4_K_M",
    "model_filename": "Qwen2.5-14B-Instruct-Q4_K_M.gguf",
    "ctx": 2048,
    "batch": 128,
    "ubatch": 64,
    "n_parallel": 1,
}

DEFAULT_BASE_URL = "http://127.0.0.1:8080"
DEFAULT_OUTPUT_TOKENS = 128
DEFAULT_WARMUP = 1
DEFAULT_REPS = 5


@dataclass(frozen=True)
class MatrixConfig:
    """One Stage B cell (B1–B10). Declarative launch intent only."""

    id: str
    label: str
    host_scope: str  # pc | server | both
    host_mode: str  # native | rpc_loopback | distributed
    backends: tuple[str, ...]  # cpu, cuda, vulkan, …
    exclude_gpus: tuple[str, ...] = ()
    use_rpc: bool = False
    loopback_rpc: bool = False
    manual_alloc: bool = False
    schedule_mode: str | None = None
    notes: str = ""

    def device_config(self) -> dict[str, Any]:
        """Stable identity payload for benchmark_db device_config_key."""
        workers: list[dict[str, str]] = []
        for be in self.backends:
            workers.append(
                {
                    "id": f"{self.id}:{be}",
                    "endpoint": f"matrix://{self.id}/{be}",
                    "name": be,
                }
            )
        for gpu in self.exclude_gpus:
            workers.append(
                {
                    "id": f"{self.id}:exclude:{gpu}",
                    "endpoint": f"matrix://{self.id}/exclude/{gpu}",
                    "name": f"exclude:{gpu}",
                }
            )
        if self.manual_alloc:
            workers.append(
                {
                    "id": f"{self.id}:manual",
                    "endpoint": f"matrix://{self.id}/manual",
                    "name": "manual_alloc",
                }
            )
        return {
            "matrix_id": self.id,
            "host_scope": self.host_scope,
            "host_mode": self.host_mode,
            "backends": list(self.backends),
            "exclude_gpus": list(self.exclude_gpus),
            "use_rpc": self.use_rpc,
            "loopback_rpc": self.loopback_rpc,
            "manual_alloc": self.manual_alloc,
            "workers": workers,
        }

    def runtime_config(self) -> dict[str, Any]:
        """Expected effective placement/settings to compare with live observation."""
        return {
            "matrix_id": self.id,
            "host_scope": self.host_scope,
            "host_mode": self.host_mode,
            "backends": list(self.backends),
            "exclude_gpus": list(self.exclude_gpus),
            "use_rpc": self.use_rpc,
            "loopback_rpc": self.loopback_rpc,
            "manual_alloc": self.manual_alloc,
            "schedule_mode": self.schedule_mode,
            "constants": dict(MATRIX_CONSTANTS),
        }


# B1–B10 matrix (constant model/ctx/batch/ubatch/np across all cells).
MATRIX: tuple[MatrixConfig, ...] = (
    MatrixConfig(
        id="B1",
        label="PC CPU",
        host_scope="pc",
        host_mode="native",
        backends=("cpu",),
        notes="Isolated PC CPU-only control; record OOM/cannot-fit honestly.",
    ),
    MatrixConfig(
        id="B2",
        label="PC CPU+CUDA",
        host_scope="pc",
        host_mode="native",
        backends=("cpu", "cuda"),
        notes="Isolated PC CPU + CUDA (GTX 1050 class) control.",
    ),
    MatrixConfig(
        id="B3",
        label="Server CPU",
        host_scope="server",
        host_mode="native",
        backends=("cpu",),
        notes="Isolated cluster-server CPU-only control.",
    ),
    MatrixConfig(
        id="B4",
        label="Server CPU+Vulkan",
        host_scope="server",
        host_mode="native",
        backends=("cpu", "vulkan"),
        notes="Isolated server CPU + Vulkan (GTX 960M class) control.",
    ),
    MatrixConfig(
        id="B5",
        label="PC via loopback RPC",
        host_scope="pc",
        host_mode="rpc_loopback",
        backends=("cpu", "cuda"),
        use_rpc=True,
        loopback_rpc=True,
        notes="Repeat PC placement through 127.0.0.1 RPC to estimate RPC overhead.",
    ),
    MatrixConfig(
        id="B6",
        label="Both CPU-only",
        host_scope="both",
        host_mode="distributed",
        backends=("pc_cpu", "server_cpu"),
        use_rpc=True,
        exclude_gpus=("1050", "960M"),
        notes="PC + server CPUs only; GPUs excluded.",
    ),
    MatrixConfig(
        id="B7",
        label="Current hetero",
        host_scope="both",
        host_mode="distributed",
        backends=("pc_cpu", "pc_cuda", "server_cpu", "server_vulkan"),
        use_rpc=True,
        schedule_mode="fastest",
        notes="Current four-device hetero placement (PC CUDA/CPU + server Vulkan/CPU).",
    ),
    MatrixConfig(
        id="B8",
        label="Both without 960M",
        host_scope="both",
        host_mode="distributed",
        backends=("pc_cpu", "pc_cuda", "server_cpu"),
        use_rpc=True,
        exclude_gpus=("960M",),
        notes="Hetero minus GTX 960M (server Vulkan).",
    ),
    MatrixConfig(
        id="B9",
        label="Both without 1050",
        host_scope="both",
        host_mode="distributed",
        backends=("pc_cpu", "server_cpu", "server_vulkan"),
        use_rpc=True,
        exclude_gpus=("1050",),
        notes="Hetero minus GTX 1050 (PC CUDA).",
    ),
    MatrixConfig(
        id="B10",
        label="Optimized manual allocation",
        host_scope="both",
        host_mode="distributed",
        backends=("pc_cpu", "pc_cuda", "server_cpu", "server_vulkan"),
        use_rpc=True,
        manual_alloc=True,
        notes="Manual tensor-split / layer alloc after measured trials; verify actual alloc.",
    ),
)

MATRIX_BY_ID: dict[str, MatrixConfig] = {c.id: c for c in MATRIX}


def model_hash_for_constants(extra: str | None = None) -> str:
    """Stable model_hash tag for Stage B rows (not a file digest unless provided)."""
    return benchmark_db.model_hash_for_config(
        model_id=str(MATRIX_CONSTANTS["model_id"]),
        quant=str(MATRIX_CONSTANTS["quant"]),
        ctx=int(MATRIX_CONSTANTS["ctx"]),
        batch=int(MATRIX_CONSTANTS["batch"]),
        ubatch=int(MATRIX_CONSTANTS["ubatch"]),
        n_parallel=int(MATRIX_CONSTANTS["n_parallel"]),
        extra=extra or "",
    )


def resolve_configs(only: list[str] | None) -> list[MatrixConfig]:
    if not only:
        return list(MATRIX)
    out: list[MatrixConfig] = []
    seen: set[str] = set()
    for raw in only:
        key = raw.strip().upper()
        if not key:
            continue
        if key not in MATRIX_BY_ID:
            raise ValueError(f"Unknown matrix id {raw!r}; expected one of {', '.join(MATRIX_BY_ID)}")
        if key in seen:
            continue
        seen.add(key)
        out.append(MATRIX_BY_ID[key])
    if not out:
        raise ValueError("No matrix configs selected")
    return out


def build_plan(
    configs: list[MatrixConfig],
    *,
    dry_run: bool,
    output_tokens: int = DEFAULT_OUTPUT_TOKENS,
    warmup: int = DEFAULT_WARMUP,
    reps: int = DEFAULT_REPS,
    base_url: str = DEFAULT_BASE_URL,
) -> dict[str, Any]:
    """Build a serializable Stage B plan (no side effects)."""
    cells: list[dict[str, Any]] = []
    for cfg in configs:
        cells.append(
            {
                "id": cfg.id,
                "label": cfg.label,
                "host_scope": cfg.host_scope,
                "host_mode": cfg.host_mode,
                "backends": list(cfg.backends),
                "exclude_gpus": list(cfg.exclude_gpus),
                "use_rpc": cfg.use_rpc,
                "loopback_rpc": cfg.loopback_rpc,
                "manual_alloc": cfg.manual_alloc,
                "schedule_mode": cfg.schedule_mode,
                "notes": cfg.notes,
                "device_config": cfg.device_config(),
                "device_config_key": benchmark_db.make_device_config_key(cfg.device_config()),
                "llama_flags": {
                    "-c": MATRIX_CONSTANTS["ctx"],
                    "-b": MATRIX_CONSTANTS["batch"],
                    "-ub": MATRIX_CONSTANTS["ubatch"],
                    "-np": MATRIX_CONSTANTS["n_parallel"],
                },
            }
        )
    return {
        "stage": "B",
        "dry_run": dry_run,
        "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "constants": dict(MATRIX_CONSTANTS),
        "experimental_tok_s_targets": list(EXPERIMENTAL_TOK_S_TARGETS),
        "workload": {
            "output_tokens": output_tokens,
            "warmup": warmup,
            "reps": reps,
            "base_url": base_url,
            "streaming_ttft": True,
        },
        "live_requirements": {
            "prepare_adapter": "factory returning snapshot/prepare/observe/restore callbacks",
            "operator_config": "required host, binary, devices, and settings values per selected cell",
            "restore": "original state is restored in a finally block after every successful snapshot",
            "placement_check": "exact configuration, readiness, actual allocation, and placement_match required before warmup",
            "rpc_observation": "ordered active network_endpoints required for RPC cells",
            "config_mutation_opt_in": "--allow-config-mutations",
            "inference_opt_in": "--allow-live-inference",
            "measurements_per_cell": DEFAULT_REPS,
        },
        "model_hash": model_hash_for_constants(),
        "cells": cells,
        "record_fields": [
            "load_time_s",
            "prefill_tok_s",
            "decode_tok_s",
            "ttft_ms",
            "wall_s",
            "e2e_s",
            "peak_ram_mib",
            "peak_vram_mib",
            "network_rtt_ms",
            "network_key",
            "network_bytes",
            "temperature",
            "actual_layer_alloc",
            "errors_json",
            "restarts",
            "layer_split",
            "output_tokens",
        ],
        "ranking": {
            "primary": "median e2e_s / wall_s at matched output_tokens",
            "secondary": "median ttft_ms (reported separately)",
        },
    }


@dataclass
class RunMetrics:
    """Best-effort measurement bag; unset fields stay None (never invented)."""

    load_time_s: float | None = None
    prefill_tok_s: float | None = None
    decode_tok_s: float | None = None
    ttft_ms: float | None = None
    wall_s: float | None = None
    e2e_s: float | None = None
    output_tokens: int | None = None
    peak_ram_mib: float | None = None
    peak_vram_mib: float | None = None
    network_rtt_ms: float | None = None
    network_bytes: float | None = None
    temperature: float | None = None
    layer_split: str | None = None
    actual_layer_alloc: Any = None
    restarts: int | None = None
    errors: list[str] = field(default_factory=list)
    engine_version: str | None = None
    ok: bool = False
    notes: str | None = None


ExecutorFn = Callable[[MatrixConfig, dict[str, Any]], RunMetrics]
OperatorCellConfig = dict[str, Any]

OPERATOR_CONFIG_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "Stage B operator preparation configuration",
    "type": "object",
    "required": ["schema_version", "cells"],
    "additionalProperties": False,
    "properties": {
        "schema_version": {"const": 1},
        "cells": {
            "type": "object",
            "description": "Operator-supplied values keyed by selected B1-B10 cell id.",
            "propertyNames": {"pattern": "^B(?:[1-9]|10)$"},
            "additionalProperties": {
                "type": "object",
                "required": ["host", "binary", "devices", "settings"],
                "additionalProperties": False,
                "properties": {
                    "host": {"type": "string", "minLength": 1},
                    "binary": {"type": "string", "minLength": 1},
                    "devices": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"type": "string", "minLength": 1},
                    },
                    "settings": {
                        "type": "object",
                        "description": "Operator-defined configuration; no launch defaults are supplied.",
                    },
                },
            },
        },
    },
}


class PreparationAdapter:
    """Lifecycle contract implemented by an operator-provided adapter factory.

    The adapter must implement snapshot, prepare, observe, and restore methods.
    ``observe`` returns ``configuration`` (the cell runtime_config plus the exact
    operator values under ``operator``), ``ready=True``, ``placement_match=True``,
    and a non-empty ``actual_layer_alloc`` mapping. RPC cells also report the
    active ordered ``network_endpoints``. It owns all host-specific mechanics;
    this harness supplies no commands, binary paths, device identities, or launch
    defaults.
    """

    def snapshot(
        self, cfg: MatrixConfig, workload: dict[str, Any], cell: OperatorCellConfig
    ) -> Any:
        raise NotImplementedError

    def prepare(
        self,
        cfg: MatrixConfig,
        workload: dict[str, Any],
        cell: OperatorCellConfig,
        original_state: Any,
    ) -> None:
        raise NotImplementedError

    def observe(
        self, cfg: MatrixConfig, workload: dict[str, Any], cell: OperatorCellConfig
    ) -> dict[str, Any]:
        raise NotImplementedError

    def restore(
        self, cfg: MatrixConfig, workload: dict[str, Any], original_state: Any
    ) -> None:
        raise NotImplementedError


def validate_operator_config(
    payload: Any, configs: list[MatrixConfig]
) -> dict[str, OperatorCellConfig]:
    """Validate operator values for every selected cell without filling defaults."""
    if not isinstance(payload, dict) or set(payload) != {"schema_version", "cells"}:
        raise ValueError("Preparation config must contain only schema_version and cells.")
    if payload.get("schema_version") != 1:
        raise ValueError("Preparation config schema_version must be 1.")
    cells = payload.get("cells")
    if not isinstance(cells, dict):
        raise ValueError("Preparation config cells must be an object.")
    unknown_cells = set(cells) - set(MATRIX_BY_ID)
    if unknown_cells:
        raise ValueError(
            f"Preparation config contains unknown cells: {', '.join(sorted(unknown_cells))}."
        )

    validated: dict[str, OperatorCellConfig] = {}
    required_keys = {"host", "binary", "devices", "settings"}
    for cfg in configs:
        cell = cells.get(cfg.id)
        if not isinstance(cell, dict):
            raise ValueError(f"{cfg.id} has no operator preparation values.")
        if set(cell) != required_keys:
            missing = sorted(required_keys - set(cell))
            extra = sorted(set(cell) - required_keys)
            details = []
            if missing:
                details.append(f"missing {', '.join(missing)}")
            if extra:
                details.append(f"unexpected {', '.join(extra)}")
            raise ValueError(
                f"{cfg.id} operator values must have exactly host, binary, devices, "
                f"settings ({'; '.join(details)})."
            )
        if not isinstance(cell["host"], str) or not cell["host"].strip():
            raise ValueError(f"{cfg.id} operator host must be a non-empty string.")
        if not isinstance(cell["binary"], str) or not cell["binary"].strip():
            raise ValueError(f"{cfg.id} operator binary must be a non-empty string.")
        devices = cell["devices"]
        if not isinstance(devices, list) or not devices or any(
            not isinstance(device, str) or not device.strip() for device in devices
        ):
            raise ValueError(f"{cfg.id} operator devices must be a non-empty list of strings.")
        if not isinstance(cell["settings"], dict):
            raise ValueError(f"{cfg.id} operator settings must be an object.")
        validated[cfg.id] = dict(cell)
    return validated


def _require_adapter_contract(adapter: Any) -> None:
    missing = [
        name
        for name in ("snapshot", "prepare", "observe", "restore")
        if not callable(getattr(adapter, name, None))
    ]
    if missing:
        raise ValueError(
            "Preparation adapter must implement snapshot, prepare, observe, and restore; "
            f"missing {', '.join(missing)}."
        )


def _http_json(
    method: str,
    url: str,
    body: dict[str, Any] | None = None,
    *,
    timeout: float = 600.0,
) -> tuple[int, Any, float]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method=method,
    )
    t0 = time.perf_counter()
    try:
        context = dashboard_ssl_context(req.full_url)
        kwargs = {"context": context} if context is not None else {}
        with urllib.request.urlopen(req, timeout=timeout, **kwargs) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            code = int(resp.status)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        code = int(exc.code)
    elapsed = time.perf_counter() - t0
    try:
        parsed: Any = json.loads(raw) if raw else None
    except json.JSONDecodeError:
        parsed = {"_raw": raw[:2000]}
    return code, parsed, elapsed


def verify_observed_placement(
    cfg: MatrixConfig,
    observed: dict[str, Any],
    operator_config: OperatorCellConfig | None = None,
) -> dict[str, Any]:
    """Reject measurements unless the adapter reports the exact requested config."""
    actual = observed.get("configuration")
    expected = cfg.runtime_config()
    if operator_config is not None:
        expected = {**expected, "operator": operator_config}
    if not isinstance(actual, dict):
        raise ValueError(
            f"{cfg.id} preparation did not report observed configuration; "
            "placement cannot be verified."
        )
    if actual != expected:
        raise ValueError(
            f"{cfg.id} placement mismatch: expected {expected!r}, observed {actual!r}"
        )
    if observed.get("ready") is not True:
        raise ValueError(f"{cfg.id} coordinator/workers are not ready.")
    if observed.get("placement_match") is not True:
        raise ValueError(f"{cfg.id} observed allocation does not match its prediction.")
    verification = observed.get("placement_verification")
    if verification != "runtime_verified":
        raise ValueError(
            f"{cfg.id} placement evidence is {verification!r}; runtime_verified is required."
        )
    allocation = observed.get("actual_layer_alloc")
    if not isinstance(allocation, dict) or not allocation:
        raise ValueError(f"{cfg.id} did not report observed layer/device allocation.")
    if cfg.use_rpc:
        endpoints = observed.get("network_endpoints")
        if not endpoints and isinstance(allocation.get("devices"), list):
            endpoints = [
                device.get("endpoint")
                for device in allocation["devices"]
                if isinstance(device, dict)
            ]
        if stage_f_profiles.network_key_for_endpoints(endpoints) is None:
            raise ValueError(
                f"{cfg.id} did not report valid active RPC network_endpoints."
            )
    return observed


def default_live_executor(cfg: MatrixConfig, workload: dict[str, Any]) -> RunMetrics:
    """Best-effort live cell: health + streaming completion against llama base URL.

    The matrix preparer must have configured and verified placement before this
    measurement call. TTFT is captured while the response is still streaming.
    """
    base = str(workload.get("base_url") or DEFAULT_BASE_URL).rstrip("/")
    max_tokens = int(workload.get("output_tokens") or DEFAULT_OUTPUT_TOKENS)
    metrics = RunMetrics(output_tokens=None, restarts=0, errors=[])

    try:
        code, health, _ = _http_json("GET", f"{base}/health", timeout=5.0)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        metrics.errors.append(f"health: {exc}")
        return metrics
    if code != 200:
        metrics.errors.append(f"health HTTP {code}")
        return metrics
    try:
        version_code, version_payload, _ = _http_json(
            "GET", f"{base}/version", timeout=3.0
        )
    except (urllib.error.URLError, TimeoutError, OSError):
        version_code, version_payload = 0, None
    if version_code == 200 and isinstance(version_payload, dict):
        version = version_payload.get("version")
        if isinstance(version, str) and version.strip():
            metrics.engine_version = version.strip()

    body = {
        "model": MATRIX_CONSTANTS["model_id"],
        "messages": [
            {
                "role": "user",
                "content": (
                    f"Stage B {cfg.id}: reply with a detailed paragraph. "
                    f"Target ~{max_tokens} tokens."
                ),
            }
        ],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    last: dict[str, Any] = {}
    visible_parts: list[str] = []
    try:
        context = dashboard_ssl_context(req.full_url)
        kwargs = {"context": context} if context is not None else {}
        with urllib.request.urlopen(req, timeout=600, **kwargs) as resp:
            for chunk, first_text_ms in iter_sse_chunks(resp, t0):
                last = chunk
                if ttft_ms is None and first_text_ms is not None:
                    ttft_ms = first_text_ms
                text = extract_delta_text(chunk)
                if text:
                    visible_parts.append(text)
    except urllib.error.HTTPError as exc:
        metrics.errors.append(f"completion HTTP {exc.code}: {exc.read()[:300]!r}")
        metrics.wall_s = time.perf_counter() - t0
        metrics.e2e_s = metrics.wall_s
        return metrics
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        metrics.errors.append(f"completion: {exc}")
        metrics.wall_s = time.perf_counter() - t0
        metrics.e2e_s = metrics.wall_s
        return metrics

    wall = time.perf_counter() - t0
    usage = last.get("usage") or {}
    timings = last.get("timings") or {}
    completion_tokens = usage.get("completion_tokens")
    if isinstance(completion_tokens, int):
        metrics.output_tokens = completion_tokens
    metrics.ttft_ms = ttft_ms
    if not "".join(visible_parts).strip():
        metrics.errors.append("completion contained no visible text")
    if timings.get("prompt_per_second") is not None:
        metrics.prefill_tok_s = float(timings["prompt_per_second"])
    if timings.get("predicted_per_second") is not None:
        metrics.decode_tok_s = float(timings["predicted_per_second"])
    metrics.wall_s = wall
    metrics.e2e_s = wall
    metrics.ok = not metrics.errors and ttft_ms is not None
    metrics.notes = f"live stream against {base}; cell {cfg.id} ({cfg.label})"
    return metrics


def store_metrics(
    cfg: MatrixConfig,
    metrics: RunMetrics,
    *,
    model_hash: str,
    observed: dict[str, Any] | None = None,
    series_id: str | None = None,
    series_rep: int | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Persist one matrix measurement via benchmark_db (nulls stay null)."""
    allocation = metrics.actual_layer_alloc
    actual_devices = allocation.get("devices") if isinstance(allocation, dict) else None
    operator = (
        (observed.get("configuration") or {}).get("operator")
        if isinstance(observed, dict)
        and isinstance(observed.get("configuration"), dict)
        else None
    )
    operator_devices = operator.get("devices") if isinstance(operator, dict) else None
    if isinstance(actual_devices, list) and actual_devices:
        device_config = actual_devices
    elif isinstance(operator_devices, list) and operator_devices:
        device_config = operator_devices
    else:
        device_config = cfg.device_config()

    endpoints = (
        list(observed.get("network_endpoints") or [])
        if isinstance(observed, dict)
        and isinstance(observed.get("network_endpoints"), list)
        else []
    )
    if isinstance(actual_devices, list):
        endpoints = endpoints or [
            str(device.get("endpoint"))
            for device in actual_devices
            if isinstance(device, dict) and device.get("endpoint")
        ]
    if not endpoints and isinstance(operator_devices, list):
        endpoints = [
            endpoint
            for endpoint in operator_devices
            if isinstance(endpoint, str) and ":" in endpoint
        ]

    return benchmark_db.record_run(
        model_hash,
        device_config,
        layer_split=metrics.layer_split,
        ctx=int(MATRIX_CONSTANTS["ctx"]),
        decode_tok_s=metrics.decode_tok_s,
        prefill_tok_s=metrics.prefill_tok_s,
        peak_memory_mib=metrics.peak_ram_mib,
        network_rtt_ms=metrics.network_rtt_ms,
        temperature=metrics.temperature,
        engine_version=metrics.engine_version,
        notes=metrics.notes,
        matrix_id=cfg.id,
        matrix_label=cfg.label,
        load_time_s=metrics.load_time_s,
        ttft_ms=metrics.ttft_ms,
        wall_s=metrics.wall_s,
        e2e_s=metrics.e2e_s,
        output_tokens=metrics.output_tokens,
        peak_ram_mib=metrics.peak_ram_mib,
        peak_vram_mib=metrics.peak_vram_mib,
        network_bytes=metrics.network_bytes,
        restarts=metrics.restarts,
        errors_json=(
            metrics.errors
            or (["measurement did not complete successfully"] if not metrics.ok else None)
        ),
        actual_layer_alloc=metrics.actual_layer_alloc,
        batch=int(MATRIX_CONSTANTS["batch"]),
        ubatch=int(MATRIX_CONSTANTS["ubatch"]),
        n_parallel=int(MATRIX_CONSTANTS["n_parallel"]),
        host_mode=cfg.host_mode,
        network_key=stage_f_profiles.network_key_for_endpoints(endpoints),
        series_id=series_id,
        series_rep=series_rep,
        db_path=db_path,
    )


def run_matrix(
    configs: list[MatrixConfig] | None = None,
    *,
    dry_run: bool = True,
    output_tokens: int = DEFAULT_OUTPUT_TOKENS,
    warmup: int = DEFAULT_WARMUP,
    reps: int = DEFAULT_REPS,
    base_url: str = DEFAULT_BASE_URL,
    db_path: Path | None = None,
    executor: ExecutorFn | None = None,
    adapter: Any = None,
    operator_config: dict[str, OperatorCellConfig] | None = None,
    allow_config_mutations: bool = False,
    allow_live_inference: bool = False,
    allow_all_live: bool = False,
    model_hash: str | None = None,
) -> dict[str, Any]:
    """Orchestrate B1–B10 (or a subset). Default dry_run=True (no live calls)."""
    selected = list(configs) if configs is not None else list(MATRIX)
    plan = build_plan(
        selected,
        dry_run=dry_run,
        output_tokens=output_tokens,
        warmup=warmup,
        reps=reps,
        base_url=base_url,
    )
    hash_key = model_hash or plan["model_hash"]
    plan["model_hash"] = hash_key

    if dry_run:
        plan["results"] = []
        plan["status"] = "dry_run"
        return plan
    if {cfg.id for cfg in selected} == set(MATRIX_BY_ID) and not allow_all_live:
        raise ValueError("Full live B1-B10 runs require explicit full-matrix opt-in.")
    if not allow_config_mutations:
        raise ValueError("Live matrix runs require explicit configuration-mutation opt-in.")
    if not allow_live_inference:
        raise ValueError("Live matrix runs require explicit live-inference opt-in.")
    if int(reps) != DEFAULT_REPS:
        raise ValueError(f"Live matrix runs require exactly {DEFAULT_REPS} measurements per cell.")
    if int(warmup) != DEFAULT_WARMUP:
        raise ValueError(f"Live matrix runs require exactly {DEFAULT_WARMUP} warmup per cell.")
    if adapter is None:
        raise ValueError(
            "Live matrix runs require an operator preparation adapter with snapshot, "
            "prepare, observe, and restore methods."
        )
    _require_adapter_contract(adapter)
    if operator_config is None:
        raise ValueError("Live matrix runs require explicit operator configuration values.")
    validated_config = validate_operator_config(
        {"schema_version": 1, "cells": operator_config}, selected
    )

    exec_fn = executor or default_live_executor
    workload = plan["workload"]
    results: list[dict[str, Any]] = []
    series_id = benchmark_db.begin_matrix_series(
        hash_key,
        [cfg.id for cfg in selected],
        DEFAULT_REPS,
        db_path=db_path,
    )
    plan["benchmark_series_id"] = series_id

    try:
        for cfg in selected:
            original_state: Any = None
            snapshot_taken = False
            cell_ok = False
            try:
                try:
                    original_state = adapter.snapshot(
                        cfg, workload, validated_config[cfg.id]
                    )
                    if original_state is None:
                        raise ValueError(
                            f"{cfg.id} adapter did not return an original-state snapshot."
                        )
                    snapshot_taken = True
                    adapter.prepare(
                        cfg, workload, validated_config[cfg.id], original_state
                    )
                    observed = verify_observed_placement(
                        cfg,
                        adapter.observe(cfg, workload, validated_config[cfg.id]),
                        validated_config[cfg.id],
                    )
                except Exception as exc:  # noqa: BLE001 — fail closed before measurement
                    results.append(
                        {
                            "matrix_id": cfg.id,
                            "phase": "prepare",
                            "ok": False,
                            "errors": [str(exc)],
                            "stored": None,
                        }
                    )
                else:
                    warm = exec_fn(cfg, workload)
                    if not warm.ok:
                        results.append(
                            {
                                "matrix_id": cfg.id,
                                "phase": "warmup",
                                "rep": 0,
                                "ok": False,
                                "errors": list(warm.errors)
                                or ["warmup did not complete successfully"],
                                "stored": None,
                            }
                        )
                    else:
                        completed_reps = 0
                        for rep in range(DEFAULT_REPS):
                            metrics = exec_fn(cfg, workload)
                            metrics.actual_layer_alloc = observed["actual_layer_alloc"]
                            stored = store_metrics(
                                cfg,
                                metrics,
                                model_hash=hash_key,
                                observed=observed,
                                series_id=series_id,
                                series_rep=rep,
                                db_path=db_path,
                            )
                            results.append(
                                {
                                    "matrix_id": cfg.id,
                                    "phase": "rep",
                                    "rep": rep,
                                    "ok": metrics.ok,
                                    "errors": list(metrics.errors),
                                    "decode_tok_s": metrics.decode_tok_s,
                                    "ttft_ms": metrics.ttft_ms,
                                    "e2e_s": metrics.e2e_s,
                                    "output_tokens": metrics.output_tokens,
                                    "observed_placement": observed,
                                    "stored": stored,
                                }
                            )
                            if not metrics.ok:
                                break
                            completed_reps += 1
                        cell_ok = completed_reps == DEFAULT_REPS
            finally:
                if snapshot_taken:
                    try:
                        adapter.restore(cfg, workload, original_state)
                    except Exception as exc:  # noqa: BLE001 — failed restore invalidates series
                        cell_ok = False
                        results.append(
                            {
                                "matrix_id": cfg.id,
                                "phase": "restore",
                                "ok": False,
                                "errors": [str(exc)],
                                "stored": None,
                            }
                        )

            if cell_ok and not benchmark_db.complete_matrix_series_cell(
                series_id, cfg.id, db_path=db_path
            ):
                cell_ok = False
            if not cell_ok:
                benchmark_db.fail_matrix_series(
                    series_id,
                    f"{cfg.id} did not complete all repetitions and restore successfully",
                    db_path=db_path,
                )
                break

        if not benchmark_db.finalize_matrix_series(series_id, db_path=db_path):
            benchmark_db.fail_matrix_series(
                series_id, "series did not contain every successful repetition", db_path=db_path
            )
    except BaseException as exc:
        benchmark_db.fail_matrix_series(series_id, str(exc), db_path=db_path)
        raise

    plan["results"] = results
    plan["status"] = (
        "completed"
        if results and all(row.get("ok") for row in results)
        else "failed"
    )
    plan["ranking_e2e"] = benchmark_db.rank_by_median_e2e(
        hash_key,
        output_tokens=output_tokens,
        matrix_ids=[c.id for c in selected],
        db_path=db_path,
    )
    plan["ranking_ttft"] = benchmark_db.rank_by_median_ttft(
        hash_key,
        output_tokens=output_tokens,
        matrix_ids=[c.id for c in selected],
        db_path=db_path,
    )
    return plan


def _parse_only(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    parts = [p.strip() for p in raw.replace(";", ",").split(",")]
    return [p for p in parts if p]


def _load_prepare_adapter(spec: str) -> Callable[[], Any]:
    module_name, separator, attribute = spec.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError("Preparation adapter factory must be written as module:callable.")
    factory = getattr(importlib.import_module(module_name), attribute, None)
    if not callable(factory):
        raise ValueError(f"Preparation adapter {spec!r} is not callable.")
    return factory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage B B1-B10 bench matrix (dry-run safe by default for listing)."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print/return the plan only; no load, no completions, no DB writes.",
    )
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Comma-separated matrix ids (e.g. B1 or B7,B8). Default: all B1-B10.",
    )
    parser.add_argument("--list", action="store_true", help="List matrix cells and exit.")
    parser.add_argument(
        "--rank",
        action="store_true",
        help="Print median E2E / TTFT rankings from DB (requires prior stored runs).",
    )
    parser.add_argument("--model-hash", type=str, default=None, help="Override model_hash tag.")
    parser.add_argument(
        "--output-tokens",
        type=int,
        default=DEFAULT_OUTPUT_TOKENS,
        help=f"Matched output length for workload/ranking (default {DEFAULT_OUTPUT_TOKENS}).",
    )
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument(
        "--reps",
        type=int,
        choices=(DEFAULT_REPS,),
        default=DEFAULT_REPS,
        help="Live B1-B10 runs always collect five measurements per cell.",
    )
    parser.add_argument("--base-url", type=str, default=DEFAULT_BASE_URL)
    parser.add_argument(
        "--db",
        type=str,
        default=None,
        help="SQLite path (default: cluster-dashboard/data/benchmarks.sqlite).",
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Write plan/results JSON to this path.",
    )
    parser.add_argument(
        "--all-live",
        action="store_true",
        help="Allow running the full B1-B10 matrix live (dangerous; prefer --only).",
    )
    parser.add_argument(
        "--prepare-adapter",
        type=str,
        default=None,
        help=(
            "Required for live runs: module:factory returning an adapter implementing "
            "snapshot, prepare, observe, and restore."
        ),
    )
    parser.add_argument(
        "--prepare-config",
        type=str,
        default=None,
        help="Required operator JSON with explicit host/binary/devices/settings per selected cell.",
    )
    parser.add_argument(
        "--print-adapter-schema",
        action="store_true",
        help="Print the operator preparation JSON schema and exit without live actions.",
    )
    parser.add_argument(
        "--allow-config-mutations",
        action="store_true",
        help="Explicitly allow the preparation adapter to change worker/coordinator processes or network state.",
    )
    parser.add_argument(
        "--allow-live-inference",
        action="store_true",
        help="Explicitly allow warmup and five live inference measurements per selected cell.",
    )
    args = parser.parse_args(argv)

    if args.print_adapter_schema:
        print(json.dumps(OPERATOR_CONFIG_SCHEMA, indent=2))
        return 0

    if args.list:
        for cfg in MATRIX:
            excl = f" exclude={','.join(cfg.exclude_gpus)}" if cfg.exclude_gpus else ""
            manual = " manual" if cfg.manual_alloc else ""
            print(
                f"{cfg.id}  {cfg.label:28s}  {cfg.host_mode:14s}  "
                f"backends={','.join(cfg.backends)}{excl}{manual}"
            )
            print(f"     {cfg.notes}")
        print(
            f"\nConstants: quant={MATRIX_CONSTANTS['quant']} ctx={MATRIX_CONSTANTS['ctx']} "
            f"b={MATRIX_CONSTANTS['batch']} ub={MATRIX_CONSTANTS['ubatch']} "
            f"np={MATRIX_CONSTANTS['n_parallel']}"
        )
        print(
            f"Experimental tok/s targets: {', '.join(str(x) for x in EXPERIMENTAL_TOK_S_TARGETS)}"
        )
        return 0

    db_path = Path(args.db) if args.db else None
    hash_key = args.model_hash or model_hash_for_constants()

    if args.rank:
        e2e = benchmark_db.rank_by_median_e2e(
            hash_key, output_tokens=args.output_tokens, db_path=db_path
        )
        ttft = benchmark_db.rank_by_median_ttft(
            hash_key, output_tokens=args.output_tokens, db_path=db_path
        )
        payload = {
            "model_hash": hash_key,
            "output_tokens": args.output_tokens,
            "ranking_e2e": e2e,
            "ranking_ttft": ttft,
            "experimental_tok_s_targets": list(EXPERIMENTAL_TOK_S_TARGETS),
        }
        text = json.dumps(payload, indent=2)
        print(text)
        if args.json_out:
            Path(args.json_out).write_text(text + "\n", encoding="utf-8")
        return 0

    try:
        configs = resolve_configs(_parse_only(args.only))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    # Live path: refuse accidental full matrix without --only or --all-live.
    dry_run = bool(args.dry_run)
    if not dry_run and args.only is None and not args.all_live:
        print(
            "Refusing full live B1-B10 without --only <id> or --all-live. "
            "Use --dry-run to print the plan.",
            file=sys.stderr,
        )
        return 2
    if not dry_run and not args.allow_config_mutations:
        print(
            "Refusing live configuration: pass --allow-config-mutations to permit "
            "the adapter to prepare and later restore configuration.",
            file=sys.stderr,
        )
        return 2
    if not dry_run and not args.allow_live_inference:
        print(
            "Refusing live inference: pass --allow-live-inference to run warmup and measurements.",
            file=sys.stderr,
        )
        return 2
    if not dry_run and args.warmup != DEFAULT_WARMUP:
        print(
            f"Refusing live matrix: exactly {DEFAULT_WARMUP} warmup is required per cell.",
            file=sys.stderr,
        )
        return 2
    if not dry_run and not args.prepare_adapter:
        print(
            "Refusing live matrix without --prepare-adapter module:factory; "
            "placement must be prepared, observed, and restored.",
            file=sys.stderr,
        )
        return 2
    if not dry_run and not args.prepare_config:
        print(
            "Refusing live matrix without --prepare-config containing explicit "
            "operator host/binary/device values.",
            file=sys.stderr,
        )
        return 2

    adapter = None
    operator_config = None
    if not dry_run:
        try:
            config_path = Path(args.prepare_config)
            payload = json.loads(config_path.read_text(encoding="utf-8"))
            operator_config = validate_operator_config(payload, configs)
            factory = _load_prepare_adapter(args.prepare_adapter)
            adapter = factory()
            _require_adapter_contract(adapter)
        except (
            ImportError,
            AttributeError,
            ValueError,
            OSError,
            json.JSONDecodeError,
            TypeError,
        ) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    try:
        plan = run_matrix(
            configs,
            dry_run=dry_run,
            output_tokens=args.output_tokens,
            warmup=args.warmup,
            reps=args.reps,
            base_url=args.base_url,
            db_path=db_path,
            adapter=adapter,
            operator_config=operator_config,
            allow_config_mutations=bool(args.allow_config_mutations),
            allow_live_inference=bool(args.allow_live_inference),
            allow_all_live=bool(args.all_live),
            model_hash=hash_key,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    plan["all_live"] = bool(args.all_live) and not dry_run
    text = json.dumps(plan, indent=2)
    print(text)
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
