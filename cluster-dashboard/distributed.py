#!/usr/bin/env python3
"""Distributed GGUF inference via local llama-server and ggml RPC."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import threading
import time
from copy import deepcopy
from dataclasses import dataclass
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, Mapping

from envfile import env
import mobile_rpc_policy
import mobile_canary
import mobile_policy
import mobile_runtime
import mobile_worker_profiles
import launch_plan as _launch_plan
from layer_split import schedule_layers
import load_lifecycle as _load_lifecycle
import load_progress as _load_progress
import load_stall
import memory_admission as _memory_admission
from model_manager import ModelManager
import placement_evidence as _placement_evidence
from placement_evidence import DEVICE_LAYERS_RE, LAYER_RANGE_RE, TENSOR_SPLIT_LOG_RE

# Mobile workers are intentionally capped to a safe context during admission.
MOBILE_MAX_CTX = int(os.environ.get("COMPUTE_KOMBINAT_MOBILE_MAX_CTX", "8192") or "8192")


def mobile_placement_selected(devices: Iterable[Mapping[str, Any]], mobile_hosts: Iterable[str]) -> bool:
    """Return whether a placement contains an endpoint on a mobile host."""
    hosts = {str(host).split(":", 1)[0].strip().lower() for host in mobile_hosts}
    for device in devices or ():
        endpoint = str((device or {}).get("endpoint") or "").split(":", 1)[0].strip().lower()
        if endpoint and endpoint in hosts:
            return True
    return False


def validate_mobile_context(ctx: int, devices: Iterable[Mapping[str, Any]], mobile_hosts: Iterable[str]) -> None:
    """Reject contexts that are unsafe when a mobile worker is selected."""
    if mobile_placement_selected(devices, mobile_hosts) and int(ctx) > MOBILE_MAX_CTX:
        raise ValueError(f"mobile RPC context exceeds maximum {MOBILE_MAX_CTX}")

if TYPE_CHECKING:
    from core_profile import LaunchProfile as LaunchProfileAnnotation
    from server_diagnostics import DiagnosticsSession as DiagnosticsSessionAnnotation
else:
    LaunchProfileAnnotation = Any
    DiagnosticsSessionAnnotation = Any

try:
    from core_profile import (
        COLLECTIVE_PROFILE_NAME,
        CORE_PROFILE_NAME,
        SERVER_ONLY_PROFILE_NAME,
        LaunchProfile,
        filter_to_collective_devices,
        filter_to_core_devices,
        filter_to_server_only_devices,
        get_collective_profile,
        get_core_profile,
        get_server_only_profile,
        missing_required_endpoints,
        normalize_endpoint,
        order_devices_by_endpoints,
    )
except ImportError:  # optional during partial checkouts
    COLLECTIVE_PROFILE_NAME = "collective"
    CORE_PROFILE_NAME = "core"
    SERVER_ONLY_PROFILE_NAME = "server-only"
    LaunchProfile = None  # type: ignore[misc, assignment]
    filter_to_collective_devices = None  # type: ignore[assignment]
    filter_to_core_devices = None  # type: ignore[assignment]
    filter_to_server_only_devices = None  # type: ignore[assignment]
    get_collective_profile = None  # type: ignore[assignment]
    get_core_profile = None  # type: ignore[assignment]
    get_server_only_profile = None  # type: ignore[assignment]
    missing_required_endpoints = None  # type: ignore[assignment]
    normalize_endpoint = lambda e: (e or "").strip().lower()  # type: ignore[misc, assignment]
    order_devices_by_endpoints = None  # type: ignore[assignment]

try:
    from model_profile import profile_gguf as _profile_gguf
except ImportError:  # optional; may appear later
    _profile_gguf = None

try:
    from device_profiles import get_layer_ms_map as _get_layer_ms_map
    from device_profiles import get_layer_ms_by_device as _get_layer_ms_by_device
    from device_profiles import get_rtt_map as _get_rtt_map
    from device_profiles import get_rtt_by_device as _get_rtt_by_device
except ImportError:
    _get_layer_ms_map = None
    _get_layer_ms_by_device = None
    _get_rtt_map = None
    _get_rtt_by_device = None

try:
    from benchmark_db import record_run as _record_run
except ImportError:
    _record_run = None

try:
    from server_diagnostics import (
        begin_session as _begin_diag_session,
        diagnostics_root as _diagnostics_root,
        llama_debug_verbose_args,
        llama_runtime_args,
        runtime_flags_snapshot,
        safe_tensor_split_override,
    )
except ImportError:
    _begin_diag_session = None
    _diagnostics_root = None
    llama_debug_verbose_args = lambda: []  # type: ignore[misc, assignment]
    llama_runtime_args = lambda: []  # type: ignore[misc, assignment]
    runtime_flags_snapshot = lambda: {  # type: ignore[misc, assignment]
        "flash_attn": None,
        "no_warmup": False,
    }
    safe_tensor_split_override = lambda: None  # type: ignore[misc, assignment]

MODELS_DIR = Path(env("MODELS_DIR", "/var/lib/compute-kombinat/models" if os.name != "nt" else r"D:\models"))
_LOCAL_LLAMA_DEFAULT = (
    "/opt/compute-kombinat/bin/llama-server"
    if os.name != "nt"
    else str(Path.home() / r"llama-b13501-win-cuda\llama-server.exe")
)
LOCAL_LLAMA_SERVER = Path(env("LOCAL_LLAMA_SERVER", _LOCAL_LLAMA_DEFAULT))
LLAMA_SERVER_HOST = env("LLAMA_SERVER_HOST", "127.0.0.1")
LLAMA_SERVER_PORT = int(env("LLAMA_SERVER_PORT", "8080") or "8080")

# Extra headroom on top of layer_split.MEMORY_OVERHEAD_MIB when fitting weights + KV.
PLACEMENT_MARGIN_MIB = float(env("PLACEMENT_MARGIN_MIB", "256") or "256")
SCHEDULE_MODE = (env("SCHEDULE_MODE", "fastest") or "fastest").strip().lower()
LOAD_RETRIES = max(0, int(env("LOAD_RETRIES", "1") or "1"))
LOAD_INACTIVITY_TIMEOUT_S = load_stall.load_inactivity_timeout_s()
STALL_REPLAN_RETRIES = load_stall.stall_replan_retries()
STALL_RECOVERY_ENABLED = load_stall.stall_recovery_enabled()
_INITIAL_LOAD_INACTIVITY_TIMEOUT_S = LOAD_INACTIVITY_TIMEOUT_S
_INITIAL_STALL_REPLAN_RETRIES = STALL_REPLAN_RETRIES
_INITIAL_STALL_RECOVERY_ENABLED = STALL_RECOVERY_ENABLED

READINESS_RE = re.compile(
    r"listening|HTTP server is listening|server listening|listening on",
    re.IGNORECASE,
)
ALLOCATION_RE = re.compile(
    r"split|tensor|RPC\d|offload|assigned|layer|device",
    re.IGNORECASE,
)
# Best-effort actual placement from llama-server / ggml logs.
TENSOR_SPLIT_LOG_RE = re.compile(
    r"(?:tensor[_\s-]?split|tsplit)\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?(?:\s*,\s*[0-9]+(?:\.[0-9]+)?)+)",
    re.IGNORECASE,
)
DEVICE_LAYERS_RE = re.compile(
    r"(RPC\d+|CUDA\d+|GPU\d+|CPU)\s*[:=].*?(?:layers?\s*[:=]?\s*|offload(?:ing|ed)?\s+)(\d+)",
    re.IGNORECASE,
)
LAYER_RANGE_RE = re.compile(
    r"(?:layers?|assign(?:ing|ed)?)\s+(\d+)\s*[-–]\s*(\d+)\s+(?:to|on|→|->)\s+(RPC\d+|CUDA\d+|GPU\d+|CPU)",
    re.IGNORECASE,
)
VALID_SCHEDULE_MODES = _launch_plan.VALID_SCHEDULE_MODES

KNOWN_MODELS: list[dict] = [
    {
        "id": "stories15M-q4_0",
        "name": "stories15M Q4_0",
        "filename": "stories15M-q4_0.gguf",
        "url": "",
        "approx_params": 15_000_000,
        "quant": "Q4_0",
        "size_bytes": int(18.2 * 1024 * 1024),
    },
    {
        "id": "qwen2.5-14b-instruct-q4_k_m",
        "name": "Qwen2.5 14B Instruct Q4_K_M",
        "filename": "Qwen2.5-14B-Instruct-Q4_K_M.gguf",
        "url": (
            "https://huggingface.co/bartowski/Qwen2.5-14B-Instruct-GGUF/"
            "resolve/main/Qwen2.5-14B-Instruct-Q4_K_M.gguf"
        ),
        "approx_params": 14_000_000_000,
        "quant": "Q4_K_M",
        "size_bytes": 8_988_110_976,
    },
    {
        "id": "qwen2.5-32b-instruct-q4_k_m",
        "name": "Qwen2.5 32B Instruct Q4_K_M",
        "filename": "Qwen2.5-32B-Instruct-Q4_K_M.gguf",
        "url": (
            "https://huggingface.co/bartowski/Qwen2.5-32B-Instruct-GGUF/"
            "resolve/main/Qwen2.5-32B-Instruct-Q4_K_M.gguf"
        ),
        "approx_params": 32_000_000_000,
        "quant": "Q4_K_M",
        "size_bytes": 19_851_336_576,
    },
    {
        "id": "qwen3.5-35b-a3b-q4_k_m",
        "name": "Qwen3.5 35B A3B Q4_K_M",
        "filename": "Qwen_Qwen3.5-35B-A3B-Q4_K_M.gguf",
        "url": (
            "https://huggingface.co/bartowski/Qwen_Qwen3.5-35B-A3B-GGUF/"
            "resolve/main/Qwen_Qwen3.5-35B-A3B-Q4_K_M.gguf"
        ),
        "approx_params": 35_000_000_000,
        "quant": "Q4_K_M",
        "size_bytes": 22_285_080_384,
    },
    {
        "id": "qwen3.5-35b-a3b-q3_k_m",
        "name": "Qwen3.5 35B A3B Q3_K_M",
        "filename": "Qwen_Qwen3.5-35B-A3B-Q3_K_M.gguf",
        "url": (
            "https://huggingface.co/bartowski/Qwen_Qwen3.5-35B-A3B-GGUF/"
            "resolve/main/Qwen_Qwen3.5-35B-A3B-Q3_K_M.gguf"
        ),
        "approx_params": 35_000_000_000,
        "quant": "Q3_K_M",
        "size_bytes": 17_117_951_808,
        "sha256": "eaef9194110fa86144b003e22f5058a3fb2810be0828c805ff0bec21601d2db8",
    },
]

_lock = threading.Lock()
_proc: subprocess.Popen | None = None
_log_thread: threading.Thread | None = None
_log_lines: list[str] = []
_allocation_lines: list[str] = []
_ready = False
_error: str | None = None
_loaded: dict | None = None
_placement: dict | None = None
_actual_allocation: dict | None = None
_tensor_split: str | None = None
_rpc_used: str | None = None
_schedule_mode: str | None = None
_launch_membership: dict | None = None
_admission_evidence: dict | None = None
_canary_evidence: dict | None = None
_persisted_pid: int | None = None
_diag_session: DiagnosticsSessionAnnotation | None = None
_refresh_rpc_cb: Callable[..., list[dict]] | None = None
_active_deployment: dict | None = None
_load_diagnostics: dict | None = None
_load_progress_monitor: _load_progress.LoadProgressMonitor | None = None
_active_load_wait_monitor: _load_progress.LoadProgressMonitor | None = None

_model_manager = ModelManager(MODELS_DIR, lambda: KNOWN_MODELS)

MAX_RESTART_ATTEMPTS = max(1, int(env("LLAMA_RESTART_MAX", "3") or "3"))
RESTART_BACKOFF_BASE = float(env("LLAMA_RESTART_BACKOFF", "2") or "2")
# Conservative cap: auto-reload only for tiny smoke models (no 14B/30B).
AUTO_RELOAD_MAX_BYTES = int(env("LLAMA_AUTO_RELOAD_MAX_BYTES", str(64 * 1024 * 1024)) or str(64 * 1024 * 1024))

# A dashboard restart must not erase the last accepted deployment description.
# The snapshot is advisory and is only exposed as attached state while the
# configured llama-server health endpoint is responding.
COORDINATOR_STATE_PATH = Path(
    env("COORDINATOR_STATE_PATH", str(MODELS_DIR / ".compute-kombinat-coordinator.json"))
)


def _persist_coordinator_state() -> None:
    with _lock:
        if not (_loaded and _placement and _actual_allocation):
            return
        process = _proc
        payload = {
            "schema_version": 1,
            "saved_at": time.time(),
            "pid": process.pid if process is not None and process.poll() is None else None,
            "loaded": deepcopy(_loaded),
            "placement": deepcopy(_placement),
            "actual_allocation": deepcopy(_actual_allocation),
            "tensor_split": _tensor_split,
            "rpc": _rpc_used,
            "schedule_mode": _schedule_mode,
            "membership": deepcopy(_launch_membership),
        }
    try:
        COORDINATOR_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary = COORDINATOR_STATE_PATH.with_name(COORDINATOR_STATE_PATH.name + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(COORDINATOR_STATE_PATH)
    except (OSError, TypeError, ValueError):
        # Telemetry persistence must never make a successful load fail.
        return


def _clear_persisted_coordinator_state() -> None:
    """Remove an advisory snapshot so stale placement cannot be re-adopted."""
    global _persisted_pid
    _persisted_pid = None
    try:
        COORDINATOR_STATE_PATH.unlink()
    except FileNotFoundError:
        return
    except OSError:
        return
    try:
        temporary = COORDINATOR_STATE_PATH.with_name(
            COORDINATOR_STATE_PATH.name + ".tmp"
        )
        temporary.unlink()
    except OSError:
        pass


def _restore_coordinator_state() -> None:
    global _loaded, _placement, _actual_allocation, _tensor_split, _rpc_used
    global _schedule_mode, _launch_membership, _persisted_pid
    try:
        payload = json.loads(COORDINATOR_STATE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        return
    loaded = payload.get("loaded")
    placement = payload.get("placement")
    actual = payload.get("actual_allocation")
    if not all(isinstance(value, dict) for value in (loaded, placement, actual)):
        return
    _loaded = loaded
    _placement = placement
    if isinstance(actual, dict) and actual.get("source") == "health_verified":
        # Snapshots written by older dashboard builds used the old inner
        # verification label. Normalize it so API consumers cannot mistake
        # readiness evidence for observed device placement.
        actual = dict(actual)
        actual["verification"] = "health_verified"
    _actual_allocation = actual
    _tensor_split = payload.get("tensor_split")
    _rpc_used = payload.get("rpc")
    _schedule_mode = payload.get("schedule_mode")
    persisted_pid = payload.get("pid")
    _persisted_pid = persisted_pid if isinstance(persisted_pid, int) else None
    membership = payload.get("membership")
    _launch_membership = membership if isinstance(membership, dict) else None


_restore_coordinator_state()

_deployment_lock = threading.Lock()
_deployment: dict[str, Any] = {
    "state": "HEALTHY",
    "last_error": None,
    "restart_attempts": 0,
    "max_restart_attempts": MAX_RESTART_ATTEMPTS,
    "circuit_open": False,
    "next_restart_at": 0.0,
    "last_failure_at": 0.0,
    "backoff_sec": 0.0,
}
_inference_active = 0
_last_exit_noted: int | None = None
_joint_list_devices_cb: Callable[[str], list[dict]] | None = None


LOAD_FAILURE_OBSERVATION_SOURCE = "individual_tcp_rpc_probe"


@dataclass(frozen=True)
class LoadFailureObservation:
    """Endpoint-scoped diagnostics; never used to define inference membership."""

    source: str
    core_endpoints: tuple[str, ...]
    endpoint_reachability: tuple[tuple[str, bool | None], ...]


@dataclass(frozen=True)
class LastKnownGoodSnapshot:
    """Validated deployment state captured before a candidate load can unload it."""

    path: str
    model_id: str
    ctx: int
    profile: dict[str, Any]
    loaded: dict[str, Any]
    placement: dict[str, Any]
    actual_allocation: dict[str, Any]


class LoadCancelled(RuntimeError):
    """The operator cancelled an in-flight model load."""


class LoadRecoveryError(RuntimeError):
    """Candidate load failed after a bounded attempt to restore the prior model."""

    def __init__(
        self,
        load_error: str,
        recovery_result: dict[str, Any],
    ) -> None:
        self.load_error = load_error
        self.recovery_result = recovery_result
        if recovery_result.get("accepting_requests"):
            outcome = "last-known-good model was restored; requested load was not applied"
        else:
            outcome = (
                "last-known-good recovery stopped: "
                f"{recovery_result.get('reason') or 'recovery failed'}"
            )
        super().__init__(f"{load_error}; {outcome}")


def llama_base_url() -> str:
    return f"http://{LLAMA_SERVER_HOST}:{LLAMA_SERVER_PORT}"


def catalog_by_id() -> dict[str, dict]:
    return {row["id"]: row for row in KNOWN_MODELS}


def scan_local_ggufs(directory: Path | None = None) -> list[dict]:
    root = directory or MODELS_DIR
    if not root.is_dir():
        return []
    by_name = {row["filename"]: row for row in KNOWN_MODELS}
    found: list[dict] = []
    for path in sorted(root.glob("*.gguf")):
        if not path.is_file():
            continue
        known = by_name.get(path.name)
        size = path.stat().st_size
        if known:
            found.append(
                {
                    "id": known["id"],
                    "name": known["name"],
                    "filename": path.name,
                    "path": str(path),
                    "size_bytes": size,
                    "approx_params": known.get("approx_params"),
                    "quant": known.get("quant"),
                    "catalog": True,
                    "ready": True,
                }
            )
        else:
            found.append(
                {
                    "id": path.stem,
                    "name": path.stem,
                    "filename": path.name,
                    "path": str(path),
                    "size_bytes": size,
                    "approx_params": None,
                    "quant": None,
                    "catalog": False,
                    "ready": True,
                }
            )
    return found


def list_gguf_models() -> list[dict]:
    """Catalog entries merged with files present under MODELS_DIR."""
    local = {row["filename"]: row for row in scan_local_ggufs()}
    merged: list[dict] = []
    seen: set[str] = set()
    for row in KNOWN_MODELS:
        filename = row["filename"]
        seen.add(filename)
        on_disk = local.get(filename)
        merged.append(
            {
                **row,
                "path": on_disk["path"] if on_disk else None,
                "present": on_disk is not None,
                "ready": on_disk is not None,
                "size_bytes": on_disk["size_bytes"] if on_disk else row.get("size_bytes"),
            }
        )
    for filename, row in local.items():
        if filename in seen:
            continue
        merged.append({**row, "present": True, "ready": True})
    return merged


def resolve_model_path(spec: str) -> tuple[Path, dict]:
    text = (spec or "").strip()
    if not text:
        raise ValueError("Choose a model first.")
    path = Path(text)
    if path.is_file():
        meta = _meta_for_path(path)
        return path, meta
    for row in KNOWN_MODELS:
        if text == row["id"] or text == row["filename"] or text == row["name"]:
            candidate = MODELS_DIR / row["filename"]
            if not candidate.is_file():
                raise FileNotFoundError(f"{row['filename']} is not in {MODELS_DIR}.")
            return candidate, row
    candidate = MODELS_DIR / text
    if candidate.is_file():
        return candidate, _meta_for_path(candidate)
    if not text.lower().endswith(".gguf"):
        candidate = MODELS_DIR / f"{text}.gguf"
        if candidate.is_file():
            return candidate, _meta_for_path(candidate)
    raise FileNotFoundError(f"Model {text!r} was not found.")


def _meta_for_path(path: Path) -> dict:
    for row in KNOWN_MODELS:
        if row["filename"] == path.name:
            return row
    return {
        "id": path.stem,
        "name": path.stem,
        "filename": path.name,
        "approx_params": None,
        "quant": None,
        "size_bytes": path.stat().st_size,
    }


def model_file_mib(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def estimate_kv_mib(ctx: int, approx_params: int | None) -> float:
    """Rough KV cache footprint for placement (not exact)."""
    params = approx_params or 1_000_000_000
    scale = max(0.02, params / 1_000_000_000)
    return (ctx / 2048.0) * 64.0 * scale


def resolve_schedule_mode(mode: str | None = None) -> str:
    raw = mode if (mode is not None and str(mode).strip()) else (SCHEDULE_MODE or "fastest")
    normalized = _launch_plan.normalize_schedule_mode(raw)
    return normalized if normalized is not None else "fastest"


def heuristic_n_layers(weight_mib: float) -> int:
    """Block count when GGUF profile is unavailable (matches layer_split.with_shares)."""
    if weight_mib <= 0:
        return 1
    return max(1, int(round(weight_mib / 80.0)))


def _device_is_online(dev: dict, online_endpoints: set[str] | None) -> bool:
    if dev.get("online") is False or dev.get("worker") == "down":
        return False
    if online_endpoints is None:
        return True
    endpoint = str(dev.get("endpoint") or "")
    host = endpoint.rsplit(":", 1)[0] if endpoint else ""
    online_hosts = {e.rsplit(":", 1)[0] for e in online_endpoints}
    return endpoint in online_endpoints or (host and host in online_hosts)


def partition_rpc_devices(
    rpc_devices: list[dict],
    online_endpoints: set[str] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Split into online devices (for scheduling) and explicitly marked offline."""
    online: list[dict] = []
    offline: list[dict] = []
    for raw in rpc_devices:
        row = dict(raw)
        if _device_is_online(row, online_endpoints):
            row["online"] = True
            online.append(row)
        else:
            row["online"] = False
            if "worker" not in row or row.get("worker") is None:
                row["worker"] = "down"
            offline.append(row)
    return online, offline


def load_model_profile(path: Path | None) -> dict[str, Any] | None:
    if path is None or _profile_gguf is None:
        return None
    try:
        profile = _profile_gguf(path)
    except Exception:  # noqa: BLE001 — defensive optional helper
        return None
    if not isinstance(profile, dict):
        return None
    return profile


def optional_layer_ms_map(_endpoints: Iterable[str] | None = None) -> dict[str, float] | None:
    """Load measured layer_ms map when device_profiles is available.

    Current device_profiles.get_layer_ms_map() takes an optional store path and
    returns all known endpoints; ``_endpoints`` is reserved for future filtering.
    """
    del _endpoints
    if _get_layer_ms_map is None:
        return None
    try:
        mapping = _get_layer_ms_map()
    except TypeError:
        try:
            mapping = _get_layer_ms_map(None)
        except Exception:  # noqa: BLE001
            return None
    except Exception:  # noqa: BLE001
        return None
    return mapping if isinstance(mapping, dict) else None


def optional_rtt_map(_endpoints: Iterable[str] | None = None) -> dict[str, float] | None:
    del _endpoints
    if _get_rtt_map is None:
        return None
    try:
        mapping = _get_rtt_map()
    except TypeError:
        try:
            mapping = _get_rtt_map(None)
        except Exception:  # noqa: BLE001
            return None
    except Exception:  # noqa: BLE001
        return None
    return mapping if isinstance(mapping, dict) else None


def optional_layer_ms_device_map() -> dict[str, float] | None:
    if _get_layer_ms_by_device is None:
        return None
    try:
        mapping = _get_layer_ms_by_device()
    except Exception:  # noqa: BLE001
        return None
    return mapping if isinstance(mapping, dict) else None


def optional_rtt_device_map() -> dict[str, float] | None:
    if _get_rtt_by_device is None:
        return None
    try:
        mapping = _get_rtt_by_device()
    except Exception:  # noqa: BLE001
        return None
    return mapping if isinstance(mapping, dict) else None


def _placement_failure(
    mode: str,
    error: str,
    *,
    n_layers: int = 0,
    min_devices: int = 2,
    weight_mib: float = 0.0,
    kv_mib: float = 0.0,
) -> dict[str, Any]:
    """Structured fail-closed placement result (never invents a split)."""
    policy_meta = mobile_rpc_policy.policy_metadata()
    return {
        "ok": False,
        "mode": mode,
        "tensor_split": "",
        "predicted_devices": [],
        "devices": [],
        "excluded": [],
        "n_layers": int(n_layers),
        "estimated_time_ms": None,
        "rpc_overhead_ms": None,
        "need_mib": 0.0,
        "weight_mib": float(weight_mib),
        "kv_mib": float(kv_mib),
        "margin_mib": PLACEMENT_MARGIN_MIB,
        "have_mib": 0.0,
        "min_devices": int(min_devices),
        "error": str(error or "Placement is unavailable."),
        "mobile_rpc_policy": policy_meta,
        "mobile_min_layer_share": policy_meta.get("mobile_min_layer_share"),
        "mobile_min_layer_share_source": policy_meta.get(
            "mobile_min_layer_share_source"
        ),
        "predicted": True,
        "available": False,
    }


def estimate_placement(
    rpc_devices: list[dict],
    model_mib: float,
    ctx: int,
    approx_params: int | None,
    phone_hosts: set[str] | None,
    *,
    mode: str | None = None,
    n_layers: int | None = None,
    layer_sizes_mib: list[float] | None = None,
    online_endpoints: set[str] | None = None,
    model_path: Path | str | None = None,
    kv_mib: float | None = None,
    min_devices: int = 2,
    coordinator_memory: Mapping[str, Any] | None = None,
    coordinator_available_mib: float | None = None,
    coordinator_total_mib: float | None = None,
    coordinator_source: str = "",
    load_mtp: bool = False,
) -> dict:
    """Predict layer placement via Adaptive Layer Scheduler (schedule_layers).

    Only deployable transformer/trunk blocks consume RPC layer slots.
    Prediction/MTP blocks are accounted separately (excluded for normal
    serving), token embeddings are coordinator CPU_Mapped memory, and
    output/norm/other tensors travel with the last runtime layer.  The emitted
    tensor split includes llama.cpp's output-layer unit (plus any prediction
    blocks) while device rows retain their repeating layer counts/ranges.
    """
    import gguf_inspect as _gguf_inspect

    schedule_mode = resolve_schedule_mode(mode)
    # Canonicalize input before any planning/partition step so preview and
    # launch observe the same order-independent device list.
    rpc_devices = sorted(
        [dict(row) for row in (rpc_devices or []) if isinstance(row, Mapping)],
        key=_launch_plan.canonical_device_sort_key,
    )
    coord_map: dict[str, Any] = (
        dict(coordinator_memory) if isinstance(coordinator_memory, Mapping) else {}
    )
    if coordinator_available_mib is not None:
        coord_map.setdefault("available_mib", float(coordinator_available_mib))
    if coordinator_total_mib is not None:
        coord_map.setdefault("total_mib", float(coordinator_total_mib))
    if coordinator_source and not coord_map.get("source"):
        coord_map["source"] = str(coordinator_source)

    path = Path(model_path) if model_path else None
    gguf_info = None
    if path is not None and path.is_file():
        # A readable GGUF is authoritative. Malformed/truncated metadata must
        # fail closed rather than silently falling back to heuristics.
        try:
            gguf_info = _gguf_inspect.inspect_gguf(path)
        except Exception as exc:  # noqa: BLE001 — fail closed on inspector errors
            return _placement_failure(
                schedule_mode,
                f"GGUF model metadata is invalid or malformed: {path}: {exc}",
                min_devices=min_devices,
            )
        if gguf_info is None:
            return _placement_failure(
                schedule_mode,
                f"GGUF model metadata is invalid or malformed: {path}: inspector unavailable",
                min_devices=min_devices,
            )
        if not gguf_info.ok:
            return _placement_failure(
                schedule_mode,
                f"GGUF model metadata is invalid or malformed: {path}: "
                f"{gguf_info.error or 'unknown error'}",
                min_devices=min_devices,
            )
        if gguf_info.data_truncated:
            return _placement_failure(
                schedule_mode,
                f"GGUF model metadata is invalid (truncated tensor payload): {path}",
                min_devices=min_devices,
            )
        if int(gguf_info.n_layers) <= 0:
            return _placement_failure(
                schedule_mode,
                f"GGUF model metadata is invalid: {path} declares no layers",
                min_devices=min_devices,
            )
        if len(gguf_info.layer_bytes) != int(gguf_info.n_layers):
            return _placement_failure(
                schedule_mode,
                f"GGUF model metadata is invalid: {path} layer byte table is inconsistent",
                min_devices=min_devices,
            )

    profile = load_model_profile(path)

    weight_mib = float(model_mib)
    total_weight_mib = weight_mib
    coordinator_mapped_mib = 0.0
    prediction_mib = 0.0
    prediction_blocks = 0
    prediction_layers: list[int] = []
    model_blocks: int | None = None
    transformer_blocks: int | None = None
    model_sizes: dict[str, Any] | None = None
    layers = n_layers
    sizes = layer_sizes_mib
    if profile:
        if profile.get("weight_mib") is not None:
            weight_mib = float(profile["weight_mib"])
            total_weight_mib = weight_mib
        elif profile.get("size_mib") is not None:
            weight_mib = float(profile["size_mib"])
            total_weight_mib = weight_mib
        if layers is None and profile.get("n_layers") is not None:
            layers = int(profile["n_layers"])
        if sizes is None and profile.get("layer_sizes_mib"):
            sizes = list(profile["layer_sizes_mib"])

    # Prefer exact GGUF tensor metadata over heuristics/profile stubs so
    # placement and admission agree on real layer count (including uneven
    # MoE layers) and exact tensor weight bytes (excluding file padding).
    if gguf_info is not None:
        table = gguf_info.size_table
        if table is not None:
            layers = int(table.n_layers)
            trunk_bytes = tuple(table.layer_bytes)
            output_bytes = int(table.output_bytes)
            norm_bytes = int(table.norm_bytes)
            other_bytes = int(table.other_bytes)
            model_sizes = table.as_dict()
        else:
            layers = int(gguf_info.deployable_layer_count)
            trunk_bytes = tuple(gguf_info.deployable_layer_bytes)
            output_bytes = int(gguf_info.output_bytes)
            norm_bytes = int(gguf_info.norm_bytes)
            other_bytes = int(gguf_info.other_bytes)
        if layers <= 0:
            return _placement_failure(
                schedule_mode,
                f"GGUF model metadata is invalid: {path} has no deployable trunk layers",
                min_devices=min_devices,
            )
        scale = 1.0 / (1024.0 * 1024.0)
        sizes = [int(value) * scale for value in trunk_bytes]
        # Token embeddings stay in coordinator CPU_Mapped memory.  Output,
        # global norm and any other non-layer tensors travel with the last
        # runtime layer exactly once; prediction/MTP bytes are separate and
        # excluded from normal serving (load_mtp=False).
        if sizes:
            sizes[-1] += (output_bytes + norm_bytes + other_bytes) * scale
        total_weight_mib = gguf_info.total_bytes * scale
        coordinator_mapped_mib = gguf_info.embedding_bytes * scale
        prediction_mib = gguf_info.prediction_bytes * scale
        prediction_blocks = int(gguf_info.prediction_blocks)
        prediction_layers = [int(layer) for layer in gguf_info.prediction_layers]
        model_blocks = int(gguf_info.n_layers)
        transformer_blocks = int(gguf_info.transformer_blocks)
        weight_mib = sum(sizes) if sizes else gguf_info.rpc_weight_mib
    elif transformer_blocks is None:
        transformer_blocks = int(layers) if layers is not None else None
        model_blocks = transformer_blocks

    if layers is None:
        layers = heuristic_n_layers(weight_mib)

    kv_source = ""
    kv_cache: dict[str, Any] | None = None
    if kv_mib is None:
        if gguf_info is not None:
            kv_est = gguf_info.estimate_kv_cache(ctx)
            kv_cache = kv_est.as_dict()
            if kv_est.ok:
                kv_mib = kv_est.total_mib
                kv_source = "gguf_metadata"
            elif kv_est.reason in {"malformed_metadata", "invalid_context", "invalid_arguments"}:
                return _placement_failure(
                    schedule_mode,
                    f"GGUF KV metadata is invalid: {kv_est.error or kv_est.reason}",
                    n_layers=int(layers or 0),
                    min_devices=min_devices,
                    weight_mib=weight_mib,
                )
            else:
                # Missing KV metadata: preserve legacy dense fallback behavior.
                kv_mib = estimate_kv_mib(ctx, approx_params)
                kv_source = "legacy_fallback"
        elif profile and profile.get("kv_mib") is not None:
            kv_mib = float(profile["kv_mib"])
            kv_source = "profile"
        else:
            kv_mib = estimate_kv_mib(ctx, approx_params)
            kv_source = "legacy_fallback"
    else:
        kv_source = "explicit"

    online_devs, offline_devs = partition_rpc_devices(rpc_devices, online_endpoints)
    # Mark offline explicitly so schedule_layers / build_budgets exclude them.
    for row in offline_devs:
        row["online"] = False
        row["worker"] = row.get("worker") or "down"

    # Pass only online devices into the scheduler; attach offline as excluded later.
    endpoints = [str(d["endpoint"]) for d in online_devs if d.get("endpoint")]
    layer_ms = optional_layer_ms_map(endpoints)
    rtt = optional_rtt_map(endpoints)
    layer_ms_by_device = optional_layer_ms_device_map()
    rtt_by_device = optional_rtt_device_map()

    # When ≥2 online workers, distributed placement is mandatory (min_devices≥2).
    effective_min = min_devices
    if len(online_devs) >= 2:
        effective_min = max(2, min_devices)

    plan = schedule_layers(
        online_devs,
        model_mib=weight_mib,
        n_layers=int(layers),
        layer_sizes_mib=sizes,
        mode=schedule_mode,  # type: ignore[arg-type]
        ctx=ctx,
        kv_mib=float(kv_mib),
        phone_hosts=phone_hosts,
        online_endpoints=None,  # already filtered to online
        layer_ms_by_endpoint=layer_ms,
        rtt_by_endpoint=rtt,
        layer_ms_by_device=layer_ms_by_device,
        rtt_by_device=rtt_by_device,
        min_devices=effective_min,
        require_phone_qualification=True,
    )
    payload = plan.as_dict()
    predicted = [dict(row) for row in payload.get("devices") or []]
    base_counts = [
        int(row.get("split", row.get("layers", 0)) or 0) for row in predicted
    ]
    runtime_parts: tuple[int, ...] = ()
    if predicted and all(part > 0 for part in base_counts):
        runtime_parts = _gguf_inspect.runtime_tensor_split_for_layer_counts(
            base_counts,
            include_output_layer=True,
            prediction_blocks=int(prediction_blocks),
        )
        for row, base_count, runtime_part in zip(predicted, base_counts, runtime_parts):
            row["repeating_split"] = int(base_count)
            row["split"] = int(runtime_part)
        emitted_tensor_split = ",".join(str(part) for part in runtime_parts)
    else:
        emitted_tensor_split = payload.get("tensor_split") or ""

    excluded = list(payload.get("excluded") or [])
    for row in sorted(offline_devs, key=_launch_plan.canonical_device_sort_key):
        excluded.append(
            {
                "endpoint": str(row.get("endpoint") or ""),
                "kind": str(row.get("kind") or ""),
                "reason": "RPC worker offline",
                "id": str(row.get("id") or ""),
            }
        )

    need_mib = weight_mib + float(kv_mib) + PLACEMENT_MARGIN_MIB
    runtime_layer_units = (
        int(layers) + int(prediction_blocks) + 1
        if predicted and int(payload.get("n_layers") or layers) > 0
        else None
    )
    result = {
        "ok": bool(payload.get("ok")),
        "mode": schedule_mode,
        "tensor_split": emitted_tensor_split,
        "predicted_devices": predicted,
        "devices": predicted,  # compat alias
        "excluded": excluded,
        "n_layers": payload.get("n_layers") or layers,
        "model_blocks": model_blocks,
        "transformer_blocks": transformer_blocks,
        "prediction_blocks": prediction_blocks,
        "prediction_layers": prediction_layers,
        "estimated_time_ms": payload.get("estimated_time_ms"),
        "rpc_overhead_ms": payload.get("rpc_overhead_ms"),
        "need_mib": payload.get("need_mib") if payload.get("need_mib") else need_mib,
        "weight_mib": weight_mib,
        "total_weight_mib": total_weight_mib,
        "rpc_weight_mib": weight_mib,
        "coordinator_mapped_mib": coordinator_mapped_mib,
        "prediction_mib": prediction_mib,
        "runtime_layer_units": runtime_layer_units,
        "load_mtp": bool(load_mtp),
        "kv_mib": float(kv_mib),
        "kv_source": kv_source,
        "kv_cache": kv_cache,
        "margin_mib": PLACEMENT_MARGIN_MIB,
        "have_mib": payload.get("have_mib"),
        "min_devices": effective_min,
        "error": payload.get("error") or "",
        "qualified_phones": payload.get("qualified_phones", 0),
        "phone_min_layers": payload.get("phone_min_layers", 0),
        "phone_quota_percent": payload.get("phone_quota_percent", 0),
        "phone_quota_total_layers": payload.get("phone_quota_total_layers", 0),
        "phone_quota": payload.get("phone_quota"),
        "mobile_min_layer_share": payload.get("mobile_min_layer_share", 0.0),
        "mobile_min_layer_share_source": payload.get(
            "mobile_min_layer_share_source", ""
        ),
        "mobile_rpc_policy": payload.get("mobile_rpc_policy")
        or mobile_rpc_policy.policy_metadata(),
        "mobile_rpc_enabled": bool(
            (payload.get("mobile_rpc_policy") or {}).get("enabled")
            if isinstance(payload.get("mobile_rpc_policy"), Mapping)
            else mobile_rpc_policy.mobile_rpc_enabled()
        ),
        "mobile_worker_overhead_mib": (
            (payload.get("mobile_rpc_policy") or {}).get("worker_overhead_mib")
            if isinstance(payload.get("mobile_rpc_policy"), Mapping)
            else mobile_rpc_policy.mobile_worker_overhead_mib()
        ),
        "mobile_worker_overhead_source": (
            (payload.get("mobile_rpc_policy") or {}).get("overhead_source")
            if isinstance(payload.get("mobile_rpc_policy"), Mapping)
            else mobile_rpc_policy.mobile_worker_overhead_source()
        ),
        "profile": payload.get("profile", schedule_mode),
        "predicted": True,
    }
    if model_sizes is not None:
        result["model_sizes"] = model_sizes
    if coord_map:
        result["coordinator_memory"] = coord_map
    if not result["ok"] and not result["error"]:
        result["error"] = "Model does not fit the cluster under the current schedule."
    return result

def _metadata_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not (number == number) or number in (float("inf"), float("-inf")):
        return None
    return number


def inspect_model_metadata(
    spec_or_path: str | Path,
    meta: dict | None = None,
) -> dict[str, Any]:
    """Return JSON-safe model metadata, GGUF-inspected when readable.

    Readable malformed/truncated GGUF files fail closed with
    ``ok=False, available=False`` and an actionable error. Unknown values are
    ``None`` rather than fabricated sizes.
    """
    provided_meta = dict(meta) if isinstance(meta, Mapping) else {}
    raw_text = str(spec_or_path).strip() if spec_or_path is not None else ""
    direct = (
        spec_or_path
        if isinstance(spec_or_path, Path)
        else (Path(raw_text) if raw_text else None)
    )
    path: Path | None = None
    resolved_meta: dict[str, Any] = {}
    resolve_error: str | None = None
    if direct is not None and raw_text and direct.is_file():
        path = direct
        try:
            resolved_meta = dict(_meta_for_path(path) or {})
        except Exception:  # noqa: BLE001 — metadata lookup must not raise
            resolved_meta = {}
        resolved_meta.update(provided_meta)
    elif not raw_text:
        resolve_error = "Choose a model first."
        resolved_meta = dict(provided_meta)
    else:
        try:
            path, resolved = resolve_model_path(raw_text)
            resolved_meta = dict(resolved or {})
        except Exception as exc:  # noqa: BLE001 — return structured error
            resolve_error = str(exc) or f"Model {raw_text!r} was not found."
            resolved_meta = dict(provided_meta)
        else:
            resolved_meta.update(provided_meta)

    def _base(
        *,
        ok: bool,
        available: bool,
        error: str | None,
        metadata_source: str | None,
        path_value: str | None,
        file_size_bytes: int | None,
    ) -> dict[str, Any]:
        filename = resolved_meta.get("filename") or (
            Path(path_value).name if path_value else None
        )
        model_id = resolved_meta.get("id") or resolved_meta.get("model_id")
        if model_id is None and filename:
            model_id = Path(str(filename)).stem
        name = resolved_meta.get("name") or (
            Path(str(filename)).stem if filename else None
        )
        size_mib = (
            float(file_size_bytes) / (1024.0 * 1024.0)
            if file_size_bytes is not None
            else None
        )
        return {
            "ok": bool(ok),
            "available": bool(available),
            "error": error,
            "metadata_source": metadata_source,
            "model_id": str(model_id) if model_id is not None else None,
            "name": str(name) if name is not None else None,
            "filename": str(filename) if filename is not None else None,
            "path": path_value,
            "file_size_bytes": (
                int(file_size_bytes) if file_size_bytes is not None else None
            ),
            "file_size_mib": size_mib,
            "tensor_weight_bytes": None,
            "tensor_weight_mib": None,
            "architecture": None,
            "quant": resolved_meta.get("quant"),
            "n_layers": None,
            "transformer_blocks": None,
            "prediction_blocks": None,
            "prediction_layers": None,
            "context_length": None,
            "moe": None,
            "expert_count": None,
            "block_count": None,
            "approx_params": resolved_meta.get("approx_params"),
        }

    if path is None or not path.is_file():
        hint_path = str(direct) if isinstance(direct, Path) and raw_text else None
        return _base(
            ok=False,
            available=False,
            error=resolve_error or f"Model file was not found: {raw_text!r}",
            metadata_source=None,
            path_value=hint_path,
            file_size_bytes=None,
        )

    try:
        actual_size = int(path.stat().st_size)
    except OSError:
        actual_size = None

    try:
        import gguf_inspect as _gguf_inspect

        info = _gguf_inspect.inspect_gguf(path)
    except Exception as exc:  # noqa: BLE001 — fail closed on inspector errors
        result = _base(
            ok=False,
            available=False,
            error=f"GGUF model metadata is invalid or malformed: {path}: {exc}",
            metadata_source=None,
            path_value=str(path),
            file_size_bytes=actual_size,
        )
        return result

    if info is None or not info.ok:
        reason = info.error if info is not None else "inspector unavailable"
        return _base(
            ok=False,
            available=False,
            error=(
                f"GGUF model metadata is invalid or malformed: {path}: "
                f"{reason or 'unknown error'}"
            ),
            metadata_source=None,
            path_value=str(path),
            file_size_bytes=actual_size,
        )

    if info.data_truncated:
        return _base(
            ok=False,
            available=False,
            error=f"GGUF model metadata is invalid (truncated tensor payload): {path}",
            metadata_source=None,
            path_value=str(path),
            file_size_bytes=actual_size,
        )

    if int(info.n_layers) <= 0:
        return _base(
            ok=False,
            available=False,
            error=f"GGUF model metadata is invalid: {path} declares no layers",
            metadata_source=None,
            path_value=str(path),
            file_size_bytes=actual_size,
        )

    file_size_bytes = actual_size if actual_size is not None else int(info.file_size_bytes)
    result = _base(
        ok=True,
        available=True,
        error=None,
        metadata_source="gguf",
        path_value=str(path),
        file_size_bytes=file_size_bytes,
    )
    tensor_bytes = int(info.total_bytes)
    result.update(
        {
            "tensor_weight_bytes": tensor_bytes,
            "tensor_weight_mib": float(tensor_bytes) / (1024.0 * 1024.0),
            "architecture": info.architecture,
            "quant": info.quant if info.quant is not None else resolved_meta.get("quant"),
            "n_layers": int(info.n_layers),
            "transformer_blocks": int(info.transformer_blocks),
            "prediction_blocks": int(info.prediction_blocks),
            "prediction_layers": [int(layer) for layer in info.prediction_layers],
            "context_length": info.context_length,
            "moe": info.moe,
            "expert_count": info.expert_count,
            "block_count": info.block_count,
        }
    )
    return result


def _fingerprint_device_rows(
    devices: Iterable[Mapping[str, Any]] | None,
    *,
    phone_hosts: set[str] | None = None,
    plan: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    plan_kind: dict[tuple[str, str], str] = {}
    plan_usable: dict[tuple[str, str], Any] = {}
    if isinstance(plan, Mapping):
        for key in ("predicted_devices", "devices", "excluded"):
            for row in plan.get(key) or []:
                if not isinstance(row, Mapping):
                    continue
                endpoint = str(row.get("endpoint") or "")
                rid = str(row.get("id") or "")
                if row.get("kind") not in (None, ""):
                    kind = str(row.get("kind"))
                    plan_kind[(endpoint, rid)] = kind
                    plan_kind.setdefault((endpoint, ""), kind)
                if row.get("usable_mib") is not None:
                    plan_usable[(endpoint, rid)] = row.get("usable_mib")
                    plan_usable.setdefault((endpoint, ""), row.get("usable_mib"))
    normalized: list[dict[str, Any]] = []
    for row in devices or []:
        if not isinstance(row, Mapping):
            continue
        endpoint = str(row.get("endpoint") or "")
        rid = str(row.get("id") or "")
        kind = row.get("kind")
        if kind in (None, ""):
            kind = plan_kind.get((endpoint, rid)) or plan_kind.get((endpoint, "")) or ""
        total = _metadata_number(row.get("total_mib"))
        free = _metadata_number(row.get("free_mib"))
        if not kind and endpoint:
            try:
                from layer_split import classify as _classify

                kind = _classify(endpoint, int(total or 0), 0, phone_hosts)[0]
            except Exception:  # noqa: BLE001 — best-effort identity enrichment
                kind = ""
        usable = _metadata_number(row.get("usable_mib"))
        if usable is None:
            usable = _metadata_number(row.get("weight_budget_mib"))
        if usable is None:
            usable = _metadata_number(
                plan_usable.get((endpoint, rid), plan_usable.get((endpoint, "")))
            )
        # Volatile RPC free-memory jitter (a few tens of MiB) must not make
        # an otherwise identical placement preview look stale. Bucket memory
        # to 1 GiB; plan layer ranges/splits are included exactly below, so a
        # real placement change still invalidates the fingerprint.
        def _bucket(value: Any) -> int | None:
            number = _metadata_number(value)
            return None if number is None else int(round(float(number) / 1024.0))

        identity_row = dict(row)
        identity_row["kind"] = str(kind or "")
        identity = _launch_plan.canonical_device_identity(
            identity_row, endpoint=endpoint, kind=str(kind or "")
        )
        entry: dict[str, Any] = {
            "endpoint": endpoint,
            "device_key": identity,
            "kind": str(kind or ""),
            "total_mib": total,
            "free_mib_bucket": _bucket(free),
            "usable_mib_bucket": _bucket(usable),
        }
        allocatable_value = _metadata_number(row.get("allocatable_mib"))
        if allocatable_value is not None:
            entry["allocatable_mib_bucket"] = _bucket(allocatable_value)
        if row.get("telemetry_quality"):
            entry["telemetry_quality"] = str(row.get("telemetry_quality"))
        for extra_key in ("layers", "split", "layer_range"):
            if row.get(extra_key) is not None:
                entry[extra_key] = row.get(extra_key)
        normalized.append(entry)
    normalized.sort(
        key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":"), default=str)
    )
    return normalized


def placement_preview_fingerprint(
    preview_or_model: Mapping[str, Any] | str | Path | None = None,
    *,
    model: Mapping[str, Any] | str | Path | None = None,
    ctx: int | None = None,
    mode: str | None = None,
    auto_distribute: bool | None = None,
    devices: Iterable[Mapping[str, Any]] | None = None,
    rpc_devices: Iterable[Mapping[str, Any]] | None = None,
    model_path: str | Path | None = None,
    model_metadata: Mapping[str, Any] | None = None,
    phone_hosts: set[str] | None = None,
) -> str:
    """Stable sha256 fingerprint of model, strategy/context and device memory."""
    preview: Mapping[str, Any] | None = None
    if isinstance(preview_or_model, Mapping):
        if "model" in preview_or_model or (
            "ctx" in preview_or_model
            and "devices" in preview_or_model
            and "plan" in preview_or_model
        ):
            preview = preview_or_model
        elif model is None and model_metadata is None:
            model = preview_or_model
    elif preview_or_model is not None and model is None and model_metadata is None:
        if model_path is None:
            model = preview_or_model
    if model_metadata is not None and model is None:
        model = model_metadata
    if model is None and model_path is not None:
        model = model_path
    if preview is not None:
        if model is None:
            model = preview.get("model")
        if ctx is None:
            ctx = preview.get("ctx")
        if mode is None:
            mode = preview.get("mode")
        if auto_distribute is None:
            auto_distribute = preview.get("auto_distribute")
        if devices is None and rpc_devices is None:
            devices = preview.get("devices") or []

    if isinstance(model, Mapping):
        model_info = dict(model)
    elif model is not None:
        model_info = inspect_model_metadata(model)
    else:
        model_info = {}

    prediction_layers = model_info.get("prediction_layers")
    if isinstance(prediction_layers, (list, tuple)):
        prediction_layers = [int(layer) for layer in prediction_layers]
    elif prediction_layers is None:
        prediction_layers = []
    model_payload: dict[str, Any] = {
        "path": model_info.get("path"),
        "model_id": model_info.get("model_id") or model_info.get("id"),
        "filename": model_info.get("filename"),
        "file_size_bytes": model_info.get(
            "file_size_bytes", model_info.get("size_bytes")
        ),
        "file_size_mib": model_info.get("file_size_mib"),
        "tensor_weight_bytes": model_info.get(
            "tensor_weight_bytes", model_info.get("total_bytes")
        ),
        "tensor_weight_mib": model_info.get("tensor_weight_mib"),
        "architecture": model_info.get("architecture"),
        "quant": model_info.get("quant"),
        "n_layers": model_info.get("n_layers"),
        "transformer_blocks": model_info.get("transformer_blocks"),
        "prediction_blocks": model_info.get("prediction_blocks"),
        "prediction_layers": prediction_layers,
        "context_length": model_info.get("context_length"),
        "moe": model_info.get("moe"),
        "expert_count": model_info.get("expert_count"),
    }
    model_path_value = model_payload.get("path")
    if isinstance(model_path_value, str) and model_path_value:
        try:
            candidate = Path(model_path_value)
            if candidate.is_file():
                model_payload["mtime_ns"] = int(candidate.stat().st_mtime_ns)
        except OSError:
            pass

    device_source = devices if devices is not None else rpc_devices
    snapshot = _fingerprint_device_rows(device_source, phone_hosts=phone_hosts)
    payload = {
        "version": 1,
        "model": model_payload,
        "ctx": int(ctx) if ctx is not None else 2048,
        "mode": resolve_schedule_mode(mode),
        "auto_distribute": bool(True if auto_distribute is None else auto_distribute),
        "devices": snapshot,
        "mobile_policy_fingerprint": mobile_policy.policy_fingerprint(),
        "mobile_profiles_fingerprint": mobile_worker_profiles.profiles_fingerprint(),
        "mobile_rpc_enabled": bool(mobile_rpc_policy.mobile_rpc_enabled()),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _preview_capacity(
    plan: Mapping[str, Any],
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    plan = plan if isinstance(plan, Mapping) else {}
    meta = metadata if isinstance(metadata, Mapping) else {}
    weight_mib = _metadata_number(plan.get("weight_mib"))
    if weight_mib is None:
        weight_mib = _metadata_number(meta.get("tensor_weight_mib")) or 0.0
    total_weight_mib = _metadata_number(plan.get("total_weight_mib"))
    if total_weight_mib is None:
        total_weight_mib = _metadata_number(meta.get("tensor_weight_mib")) or weight_mib
    coordinator_mapped_mib = _metadata_number(plan.get("coordinator_mapped_mib")) or 0.0
    prediction_mib = _metadata_number(plan.get("prediction_mib")) or 0.0
    kv_mib = _metadata_number(plan.get("kv_mib")) or 0.0
    margin_mib = _metadata_number(plan.get("margin_mib"))
    if margin_mib is None:
        margin_mib = float(PLACEMENT_MARGIN_MIB)
    have_mib = _metadata_number(plan.get("have_mib")) or 0.0
    need_mib = _metadata_number(plan.get("need_mib"))
    if need_mib is None or need_mib <= 0:
        need_mib = weight_mib + kv_mib + margin_mib
    sufficient = bool(plan.get("ok"))
    coordinator_capacity: dict[str, Any] | None = None
    coordinator_deficit_mib = 0.0
    coordinator_memory = plan.get("coordinator_memory")
    if coordinator_mapped_mib > 0 and isinstance(coordinator_memory, Mapping) and coordinator_memory:
        try:
            from memory_accounting import coordinator_memory_requirement

            def _coord_first(*keys: str) -> Any:
                for key in keys:
                    if coordinator_memory.get(key) is not None:
                        return coordinator_memory.get(key)
                return None

            account = coordinator_memory_requirement(
                coordinator_mapped_mib,
                available_mib=_coord_first(
                    "available_mib", "free_mib", "memory_available_mib"
                ),
                total_mib=coordinator_memory.get("total_mib"),
                os_reserve_mib=_coord_first(
                    "os_reserve_mib", "os_worker_reserve_mib"
                ),
                reserve_mib=_coord_first("reserve_mib", "coordinator_reserve_mib"),
                compute_output_buffers_mib=coordinator_memory.get(
                    "compute_output_buffers_mib"
                ),
                compute_buffers_mib=coordinator_memory.get("compute_buffers_mib"),
                output_buffers_mib=coordinator_memory.get("output_buffers_mib"),
                source=str(coordinator_memory.get("source") or ""),
                draft_model_mib=(
                    prediction_mib
                    if bool(plan.get("load_mtp"))
                    else 0.0
                ),
            )
            coordinator_capacity = account.as_dict()
            if account.capacity_checked and not account.fits:
                sufficient = False
                coordinator_deficit_mib = float(account.deficit_mib)
        except (TypeError, ValueError):
            coordinator_capacity = None
    # ``have_mib`` comes from layer_split's weight budgets, which are already
    # net of per-device KV/compute/RPC/safety reserves. A schedulable plan is
    # therefore sufficient with zero deficit; comparing gross ``need_mib``
    # against net ``have_mib`` would report a contradictory deficit.
    deficit_mib = 0.0 if sufficient else max(
        coordinator_deficit_mib,
        max(0.0, need_mib - have_mib) if not bool(plan.get("ok")) else 0.0,
    )
    if sufficient:
        headroom = max(0.0, have_mib - weight_mib)
        message = (
            f"Model fits: weights {weight_mib:.1f} MiB, {have_mib:.1f} MiB "
            f"allocatable after reserves ({headroom:.1f} MiB headroom)."
        )
    elif coordinator_deficit_mib > 0 and bool(plan.get("ok")):
        coord = coordinator_capacity or {}
        message = (
            "Insufficient coordinator memory: coordinator needs "
            f"{float(coord.get('required_mib') or 0.0):.1f} MiB "
            f"(mapped {coordinator_mapped_mib:.1f} MiB + reserves "
            f"{float(coord.get('reserves_total_mib') or 0.0):.1f} MiB) but only "
            f"{float(coord.get('available_mib') or 0.0):.1f} MiB is available; "
            f"free at least {coordinator_deficit_mib:.1f} MiB on the coordinator."
        )
    elif deficit_mib > 0 and weight_mib > 0:
        message = (
            f"Insufficient capacity: need {need_mib:.1f} MiB "
            f"(weights {weight_mib:.1f} MiB + KV {kv_mib:.1f} MiB) but only "
            f"{have_mib:.1f} MiB is allocatable; free at least "
            f"{deficit_mib:.1f} MiB of device memory, reduce context, "
            "or choose a smaller quant."
        )
    else:
        reason = str(plan.get("error") or "placement could not be scheduled")
        message = f"Insufficient capacity: {reason}"
    capacity = {
        "sufficient": sufficient,
        "need_mib": need_mib,
        "allocatable_mib": have_mib,
        "have_mib": have_mib,
        "deficit_mib": deficit_mib,
        "message": message,
        "weight_mib": weight_mib,
        "total_weight_mib": total_weight_mib,
        "rpc_weight_mib": weight_mib,
        "coordinator_mapped_mib": coordinator_mapped_mib,
        "prediction_mib": prediction_mib,
        "kv_mib": kv_mib,
        "margin_mib": margin_mib,
    }
    if coordinator_capacity is not None:
        capacity["coordinator"] = coordinator_capacity
    return capacity

def build_placement_preview(
    model_spec_or_path: str | Path,
    *,
    rpc_devices: Iterable[Mapping[str, Any]],
    online_endpoints: Iterable[str] | None = None,
    phone_hosts: set[str] | None = None,
    mode: str = "fastest",
    ctx: int = 2048,
    auto_distribute: bool = True,
    approx_params: int | None = None,
    min_devices: int | None = None,
    coordinator_memory: Mapping[str, Any] | None = None,
    coordinator_available_mib: float | None = None,
    coordinator_total_mib: float | None = None,
    coordinator_source: str = "",
    load_mtp: bool = False,
) -> dict[str, Any]:
    """Preview placement using the exact estimate_placement/GGUF planner."""
    computed_at = time.time()
    schedule_mode = resolve_schedule_mode(mode)
    auto_flag = bool(auto_distribute)
    devices_input = sorted(
        [dict(row) for row in (rpc_devices or []) if isinstance(row, Mapping)],
        key=_launch_plan.canonical_device_sort_key,
    )
    online_set = (
        None
        if online_endpoints is None
        else {str(endpoint) for endpoint in online_endpoints if str(endpoint)}
    )
    phone_set = set(phone_hosts) if phone_hosts else None
    metadata = inspect_model_metadata(model_spec_or_path)
    warnings: list[str] = []

    ctx_value = ctx
    ctx_error: str | None = None
    try:
        parsed_ctx = int(ctx)
    except (TypeError, ValueError):
        parsed_ctx = 2048
        ctx_error = "ctx must be a positive integer."
    if ctx_error is None and parsed_ctx <= 0:
        ctx_error = "ctx must be a positive integer."
    if ctx_error is not None:
        ctx_value = ctx
    else:
        ctx_value = parsed_ctx

    online_devices, _offline_devices = partition_rpc_devices(
        [dict(row) for row in devices_input], online_set
    )

    def _finish(
        ok: bool,
        available: bool,
        error: str | None,
        plan: dict[str, Any],
    ) -> dict[str, Any]:
        devices_top = list(
            plan.get("predicted_devices") or plan.get("devices") or []
        ) if isinstance(plan, Mapping) else []
        excluded_top = list(plan.get("excluded") or []) if isinstance(plan, Mapping) else []
        capacity = _preview_capacity(plan, metadata)
        fingerprint = placement_preview_fingerprint(
            model=metadata,
            ctx=ctx_value if isinstance(ctx_value, int) else 2048,
            mode=schedule_mode,
            auto_distribute=auto_flag,
            devices=devices_top,
            phone_hosts=phone_set,
        )
        mobile_policy = (
            dict(plan.get("mobile_rpc_policy"))
            if isinstance(plan, Mapping)
            and isinstance(plan.get("mobile_rpc_policy"), Mapping)
            else mobile_rpc_policy.policy_metadata()
        )
        mobile_min_share = (
            plan.get("mobile_min_layer_share")
            if isinstance(plan, Mapping)
            and plan.get("mobile_min_layer_share") is not None
            else mobile_policy.get("mobile_min_layer_share")
        )
        mobile_min_share_source = (
            plan.get("mobile_min_layer_share_source")
            if isinstance(plan, Mapping)
            and plan.get("mobile_min_layer_share_source") is not None
            else mobile_policy.get("mobile_min_layer_share_source")
        )
        return {
            "ok": bool(ok),
            "available": bool(available),
            "error": error,
            "warnings": list(warnings),
            "model": metadata,
            "ctx": ctx_value,
            "mode": schedule_mode,
            "auto_distribute": auto_flag,
            "plan": plan,
            "devices": devices_top,
            "excluded": excluded_top,
            "capacity": capacity,
            "mobile_rpc_policy": mobile_policy,
            "mobile_rpc_enabled": bool(mobile_policy.get("enabled")),
            "mobile_worker_overhead_mib": mobile_policy.get("worker_overhead_mib"),
            "mobile_worker_overhead_source": mobile_policy.get("overhead_source"),
            "mobile_min_layer_share": mobile_min_share,
            "mobile_min_layer_share_source": mobile_min_share_source,
            "fingerprint": fingerprint,
            "computed_at": computed_at,
        }

    if not metadata.get("ok"):
        error = str(metadata.get("error") or "Model metadata is unavailable.")
        plan = _placement_failure(
            schedule_mode,
            error,
            min_devices=2 if min_devices is None else max(1, int(min_devices)),
        )
        return _finish(False, False, error, plan)

    if ctx_error is not None:
        plan = _placement_failure(
            schedule_mode,
            ctx_error,
            n_layers=int(metadata.get("n_layers") or 0),
            min_devices=2 if min_devices is None else max(1, int(min_devices)),
            weight_mib=float(metadata.get("tensor_weight_mib") or 0.0),
        )
        return _finish(False, False, ctx_error, plan)

    effective_approx = (
        approx_params
        if approx_params is not None
        else metadata.get("approx_params")
    )

    if not online_devices:
        error = "No online RPC devices are available for placement."
        plan = _placement_failure(
            schedule_mode,
            error,
            n_layers=int(metadata.get("n_layers") or 0),
            min_devices=1 if min_devices is None else max(1, int(min_devices)),
            weight_mib=float(metadata.get("tensor_weight_mib") or 0.0),
            kv_mib=estimate_kv_mib(parsed_ctx, effective_approx),
        )
        return _finish(False, False, error, plan)

    if min_devices is None:
        desired_min = 1 if len(online_devices) < 2 else 2
    else:
        desired_min = max(1, int(min_devices))

    plan = estimate_placement(
        [dict(row) for row in devices_input],
        float(metadata.get("tensor_weight_mib") or 0.0),
        parsed_ctx,
        effective_approx,
        phone_set,
        mode=schedule_mode,
        online_endpoints=online_set,
        model_path=metadata.get("path"),
        min_devices=desired_min,
        coordinator_memory=coordinator_memory,
        coordinator_available_mib=coordinator_available_mib,
        coordinator_total_mib=coordinator_total_mib,
        coordinator_source=coordinator_source,
        load_mtp=load_mtp,
    )
    if plan.get("ok"):
        return _finish(True, True, None, plan)
    error = str(
        plan.get("error")
        or "Model does not fit the cluster under the current schedule."
    )
    return _finish(False, True, error, plan)


def _server_binary() -> Path:
    if LOCAL_LLAMA_SERVER.is_file():
        return LOCAL_LLAMA_SERVER
    for sub in ("llama-b13501-win-cuda", "llama-b11200-win-cuda", "llama-b11200-win-vulkan", "llama-b11200-win"):
        candidate = Path.home() / sub / "llama-server.exe"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"llama-server was not found at {LOCAL_LLAMA_SERVER}.")


def _rpc_has_loopback(rpc: str) -> bool:
    for part in (rpc or "").split(","):
        host = part.strip().rsplit(":", 1)[0].strip().strip("[]").lower()
        if host in {"127.0.0.1", "localhost", "::1"}:
            return True
    return False


def validate_device_ids(devices: list[dict]) -> list[str]:
    """Return ordered RPC device ids; reject missing or duplicate ids."""
    ids: list[str] = []
    seen: set[str] = set()
    for index, raw in enumerate(devices):
        rid = str(raw.get("id") or "").strip()
        if not rid:
            raise ValueError(f"RPC device at index {index} is missing an id.")
        key = rid.upper()
        if key in seen:
            raise ValueError(f"Duplicate RPC device id {rid!r}.")
        seen.add(key)
        ids.append(rid)
    return ids


def _parse_rpc_endpoints(rpc: str) -> tuple[str, ...]:
    raw = str(rpc or "").strip()
    if not raw:
        raise _launch_plan.PlanValidationError("ordered --rpc endpoint list is required")
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise _launch_plan.PlanValidationError("ordered --rpc endpoint list is required")
    endpoints: list[str] = []
    for part in parts:
        normalized = normalize_endpoint(part)
        if not normalized or not _launch_plan.valid_endpoint(normalized):
            raise _launch_plan.PlanValidationError(f"invalid RPC endpoint {part!r}")
        if normalized in endpoints:
            raise _launch_plan.PlanValidationError(
                f"duplicate RPC endpoint {normalized!r}"
            )
        endpoints.append(normalized)
    return tuple(endpoints)


def offload_device_csv(
    rpc: str,
    devices: list[dict] | None,
    *,
    device_enumeration: list[dict] | None = None,
    selected_device_keys: Iterable[str] | None = None,
) -> str | None:
    """Build --device from strictly resolved global runtime RPC ids.

    ``rpc`` is the exact ordered endpoint list emitted in argv. ``devices`` are
    the selected ordered slots; ``device_enumeration`` is the complete
    enumeration of every device exposed by those endpoints (including omitted
    devices). If no explicit enumeration is supplied the provided devices are
    the complete enumeration. Never invents local RPC0.. placeholders.
    """
    if not devices:
        return None
    endpoints = _parse_rpc_endpoints(rpc)
    selected_rows = [dict(row) for row in devices if isinstance(row, Mapping)]
    if device_enumeration is not None:
        enumeration_rows = [dict(row) for row in device_enumeration if isinstance(row, Mapping)]
        if selected_device_keys is not None:
            keys = {str(key).strip() for key in selected_device_keys if str(key).strip()}
            selected_rows = []
            for row in enumeration_rows:
                endpoint = _launch_plan.device_row_endpoint(row)
                try:
                    key = _launch_plan.persistent_device_key(row, endpoint)
                except _launch_plan.PlanValidationError:
                    key = ""
                if key in keys:
                    selected_rows.append(dict(row))
    else:
        enumeration_rows = [dict(row) for row in (devices or []) if isinstance(row, Mapping)]
        if selected_device_keys is not None:
            keys = {str(key).strip() for key in selected_device_keys if str(key).strip()}
            def _matches(row: Mapping) -> bool:
                endpoint = _launch_plan.device_row_endpoint(row)
                try:
                    return _launch_plan.persistent_device_key(row, endpoint) in keys
                except _launch_plan.PlanValidationError:
                    return False
            selected_rows = [dict(row) for row in enumeration_rows if _matches(row)]
    resolution = _launch_plan.resolve_rpc_device_ids(
        selected_rows, enumeration_rows, endpoints
    )
    return ",".join(resolution.runtime_device_ids)


def runtime_flags_fingerprint(ctx: int) -> dict[str, Any]:
    """Stable runtime flags baked into llama-server argv (reuse / diagnostics)."""
    return {
        "ctx": int(ctx),
        "batch": 128,
        "ubatch": 64,
        "parallel": 1,
        "ngl": 999,
        "split_mode": "layer",
        "jinja": True,
        **runtime_flags_snapshot(),
    }


def _profile_name_and_endpoints(
    profile: LaunchProfileAnnotation | dict | None,
) -> tuple[str, list[str]]:
    if profile is None and get_core_profile is not None:
        profile = get_core_profile()
    def _normalize_name(raw: Any) -> str:
        text = str(raw or CORE_PROFILE_NAME).strip().lower()
        aliases = {
            "all": COLLECTIVE_PROFILE_NAME,
            "all-qualified": COLLECTIVE_PROFILE_NAME,
            "all_qualified": COLLECTIVE_PROFILE_NAME,
            "collective-profile": COLLECTIVE_PROFILE_NAME,
            "collective_profile": COLLECTIVE_PROFILE_NAME,
            "server_only": SERVER_ONLY_PROFILE_NAME,
            "desktop": CORE_PROFILE_NAME,
            "desktop-linux": CORE_PROFILE_NAME,
            "diagnostic": CORE_PROFILE_NAME,
        }
        return aliases.get(text.replace(" ", "-"), aliases.get(text, text))

    if isinstance(profile, dict):
        name = _normalize_name(
            profile.get("name")
            or profile.get("profile")
            or CORE_PROFILE_NAME
        )
        endpoints = [normalize_endpoint(str(e)) for e in (profile.get("endpoints") or []) if e]
        return name, endpoints
    if profile is not None and hasattr(profile, "endpoints"):
        name = _normalize_name(getattr(profile, "name", CORE_PROFILE_NAME))
        endpoints = [normalize_endpoint(str(e)) for e in profile.endpoints if e]
        return name, endpoints
    return CORE_PROFILE_NAME, []


def freeze_launch_membership(
    devices: list[dict],
    *,
    profile: LaunchProfileAnnotation | dict | None = None,
    joint_ok: bool = True,
    require_all: bool = True,
    excluded_endpoints: Iterable[Any] | None = None,
) -> dict[str, Any]:
    """Freeze an ordered endpoint/device snapshot for one launch.

    Joint probe must succeed for inference membership. Per-peer list-devices
    results are diagnostic only — callers must not pass ``joint_ok=True`` for them.
    ``excluded_endpoints`` removes stalled/quarantined endpoints from the fresh
    membership before required-endpoint validation.
    """
    if not joint_ok:
        raise RuntimeError(
            "Joint --list-devices probe failed for the launch endpoint list. "
            "Per-peer answers are diagnostic only and cannot define inference membership."
        )
    excluded_norm = {
        normalize_endpoint(str(ep))
        for ep in (excluded_endpoints or ())
        if str(ep or "").strip()
    }
    profile_name, endpoints = _profile_name_and_endpoints(profile)
    if excluded_norm and endpoints:
        endpoints = [
            ep
            for ep in endpoints
            if normalize_endpoint(str(ep)) not in excluded_norm
        ]
        if not endpoints:
            raise RuntimeError(
                "No RPC launch endpoints remain after excluding failed endpoint(s): "
                + ", ".join(sorted(excluded_norm))
            )

    if profile_name == CORE_PROFILE_NAME and filter_to_core_devices is not None:
        scoped = filter_to_core_devices(devices, endpoints or None)
    elif profile_name == SERVER_ONLY_PROFILE_NAME and filter_to_server_only_devices is not None:
        selected = (
            profile
            if LaunchProfile is not None and isinstance(profile, LaunchProfile)
            else None
        )
        scoped = filter_to_server_only_devices(devices, selected)
    elif profile_name == COLLECTIVE_PROFILE_NAME and filter_to_collective_devices is not None:
        scoped = filter_to_collective_devices(devices)
        # Collective membership is dynamic: order canonically by persistent
        # device identity (never probe RPCn order) and derive the endpoint list
        # from the qualified devices actually present.
        scoped = sorted(scoped, key=_launch_plan.canonical_device_sort_key)
    else:
        scoped = [dict(d) for d in devices]

    if excluded_norm:
        scoped = [
            row
            for row in scoped
            if normalize_endpoint(str(row.get("endpoint") or "")) not in excluded_norm
        ]
        if not scoped:
            raise RuntimeError(
                "No RPC devices remain after excluding failed endpoint(s): "
                + ", ".join(sorted(excluded_norm))
            )

    if profile_name == COLLECTIVE_PROFILE_NAME and filter_to_collective_devices is not None:
        derived: list[str] = []
        for row in scoped:
            ep = normalize_endpoint(str(row.get("endpoint") or ""))
            if ep and ep not in derived:
                derived.append(ep)
        endpoints = derived
        if not scoped:
            if (
                not mobile_rpc_policy.mobile_rpc_enabled()
                and any(
                    mobile_rpc_policy.is_mobile_row(d)
                    or str(d.get("kind") or "").strip().lower() in {"phone", "unified"}
                    for d in devices
                )
            ):
                raise RuntimeError(
                    f"{mobile_rpc_policy.MOBILE_RPC_DISABLED_REASON} "
                    f"({mobile_rpc_policy.MOBILE_RPC_DISABLED_CODE})"
                )
            raise RuntimeError(
                "No qualified devices in collective launch membership "
                "(candidate/unqualified phones are excluded)."
            )

    if not mobile_rpc_policy.mobile_rpc_enabled() and scoped:
        scoped = [
            row
            for row in scoped
            if not (
                mobile_rpc_policy.is_mobile_row(row)
                or str(row.get("kind") or "").strip().lower() in {"phone", "unified"}
            )
        ]
        if not scoped:
            raise RuntimeError(
                f"{mobile_rpc_policy.MOBILE_RPC_DISABLED_REASON} "
                f"({mobile_rpc_policy.MOBILE_RPC_DISABLED_CODE})"
            )

    if profile_name == COLLECTIVE_PROFILE_NAME and scoped:
        ordered = scoped
    elif order_devices_by_endpoints is not None and endpoints:
        ordered = order_devices_by_endpoints(scoped, endpoints)
    else:
        ordered = scoped

    if (
        profile_name != COLLECTIVE_PROFILE_NAME
        and require_all
        and endpoints
        and missing_required_endpoints is not None
    ):
        missing = missing_required_endpoints(ordered, endpoints)
        if missing:
            raise RuntimeError(
                "Required launch endpoints missing from joint probe: " + ", ".join(missing)
            )

    if not ordered:
        raise RuntimeError("No RPC devices in the frozen launch membership.")

    normalized_rows: list[dict[str, Any]] = []
    launch_endpoints: list[str] = []
    seen_endpoints: set[str] = set()
    for raw_device in ordered:
        device = dict(raw_device)
        endpoint = normalize_endpoint(str(device.get("endpoint") or "")) or str(
            device.get("endpoint") or ""
        )
        if not endpoint:
            raise RuntimeError("Frozen launch device is missing an endpoint.")
        device["endpoint"] = endpoint
        persistent = _persistent_device_id(device, endpoint)
        if not persistent:
            raise RuntimeError("Frozen launch device is missing a persistent device key.")
        device["device_key"] = persistent
        if not device.get("probe_id"):
            original_id = str(device.get("id") or "").strip()
            if original_id:
                device["probe_id"] = original_id
        normalized_rows.append(device)
        if endpoint not in seen_endpoints:
            seen_endpoints.add(endpoint)
            launch_endpoints.append(endpoint)
    _validate_launch_device_ids(normalized_rows, require_ids=False)
    resolution = _launch_plan.resolve_rpc_device_ids(
        normalized_rows,
        normalized_rows,
        launch_endpoints,
    )
    resolved_devices: list[dict[str, Any]] = []
    for index, (row, resolved) in enumerate(zip(normalized_rows, resolution.devices)):
        item = dict(row)
        item["device_key"] = str(resolved["device_key"])
        item["runtime_device_id"] = str(resolved["runtime_device_id"])
        item["placement_index"] = index
        item["id"] = str(resolved["runtime_device_id"])
        resolved_devices.append(item)
    launch_rpc = ",".join(resolution.included_endpoints)
    device_csv = ",".join(resolution.runtime_device_ids)
    return {
        "profile": profile_name,
        "endpoints": list(resolution.included_endpoints),
        "device_ids": list(resolution.runtime_device_ids),
        "runtime_device_ids": list(resolution.runtime_device_ids),
        "device_keys": list(resolution.device_keys),
        "persistent_device_keys": list(resolution.device_keys),
        "placement_indices": list(resolution.placement_indices),
        "devices": resolved_devices,
        "mapping": [
            {
                "device_key": str(row["device_key"]),
                "runtime_device_id": str(row["runtime_device_id"]),
                "endpoint": str(row["endpoint"]),
                "placement_index": int(row["placement_index"]),
            }
            for row in resolved_devices
        ],
        "rpc": launch_rpc,
        "device_csv": device_csv,
    }


def actual_placement_fingerprint(actual: dict | None) -> dict[str, Any] | None:
    if not actual:
        return None
    devices = [d for d in (actual.get("devices") or []) if isinstance(d, Mapping)]
    runtime_ids = [
        str(d.get("runtime_device_id") or d.get("id") or "") for d in devices
    ]
    device_keys = [
        str(d.get("device_key") or d.get("backend_id") or "") for d in devices
    ]
    placement_indices: list[int | None] = []
    for index, device in enumerate(devices):
        raw_index = device.get("placement_index")
        try:
            placement_indices.append(
                int(raw_index) if raw_index is not None else index
            )
        except (TypeError, ValueError):
            placement_indices.append(None)
    endpoints: list[str] = []
    for device in devices:
        endpoint = normalize_endpoint(str(device.get("endpoint") or ""))
        if endpoint and endpoint not in endpoints:
            endpoints.append(endpoint)
    return {
        "tensor_split": (actual.get("tensor_split") or "").replace(" ", ""),
        "device_ids": runtime_ids,
        "runtime_device_ids": runtime_ids,
        "device_keys": device_keys,
        "placement_indices": placement_indices,
        "rpc_endpoints": list(actual.get("rpc_endpoints") or endpoints),
        "devices": [
            {
                "placement_index": placement_indices[index] if index < len(placement_indices) else index,
                "device_key": device_keys[index] if index < len(device_keys) else "",
                "runtime_device_id": runtime_ids[index] if index < len(runtime_ids) else "",
                "endpoint": normalize_endpoint(str(device.get("endpoint") or "")),
                "layers": _device_layer_count(dict(device)),
            }
            for index, device in enumerate(devices)
        ],
        "layers": [_device_layer_count(d) for d in devices],
    }


def reuse_fingerprint(
    *,
    path: str | Path,
    ctx: int,
    schedule_mode: str,
    membership: dict[str, Any],
    tensor_split: str | None,
    actual: dict | None = None,
) -> dict[str, Any]:
    """Identity for model reuse: workers, order, split, flags, placement."""
    return {
        "path": str(path),
        "ctx": int(ctx),
        "schedule_mode": schedule_mode,
        "profile": membership.get("profile") or CORE_PROFILE_NAME,
        "endpoints": list(membership.get("endpoints") or []),
        "device_ids": list(membership.get("device_ids") or []),
        "device_keys": list(membership.get("device_keys") or []),
        "tensor_split": (tensor_split or "").replace(" ", ""),
        "runtime_flags": runtime_flags_fingerprint(ctx),
        "actual_placement": actual_placement_fingerprint(actual),
    }


def model_reuse_compatible(
    loaded: dict | None,
    candidate: dict[str, Any],
    *,
    ready: bool,
) -> bool:
    """True when the running server matches the candidate reuse fingerprint."""
    if not ready or not loaded:
        return False
    keys = (
        "path",
        "ctx",
        "schedule_mode",
        "profile",
        "endpoints",
        "device_ids",
        "device_keys",
        "tensor_split",
        "runtime_flags",
    )
    for key in keys:
        if loaded.get(key) != candidate.get(key):
            return False
    # When both sides have verified placement, require it to match too.
    left = loaded.get("actual_placement")
    right = candidate.get("actual_placement")
    if left is not None and right is not None and left != right:
        return False
    return True


def _capture_last_known_good() -> LastKnownGoodSnapshot | None:
    """Snapshot only a ready, owned deployment with verified actual placement."""
    with _lock:
        proc = _proc
        if proc is None or proc.poll() is not None or not _ready:
            return None
        loaded = deepcopy(_loaded) if _loaded else None
        profile = deepcopy(_launch_membership) if _launch_membership else None
        placement = deepcopy(_placement) if _placement else None
        actual = deepcopy(_actual_allocation) if _actual_allocation else None

    if not loaded or not profile or not placement or not actual:
        return None
    path = str(loaded.get("path") or "")
    model_id = str(loaded.get("id") or "")
    try:
        ctx = int(loaded.get("ctx"))
    except (TypeError, ValueError):
        return None
    profile_name, endpoints = _profile_name_and_endpoints(profile)
    match = placement_match(placement, actual)
    verification = placement_verification(actual, match)
    operational = (
        match is not False
        and not (isinstance(actual, dict) and actual.get("mapping_error"))
        and verification
        in {"runtime_verified", "runtime_memory_observed", "runtime_device_observed"}
    )
    if (
        not path
        or not model_id
        or ctx < 64
        or profile_name not in {
            CORE_PROFILE_NAME,
            SERVER_ONLY_PROFILE_NAME,
            COLLECTIVE_PROFILE_NAME,
        }
        or str(profile.get("profile") or "") not in {
            CORE_PROFILE_NAME,
            SERVER_ONLY_PROFILE_NAME,
            COLLECTIVE_PROFILE_NAME,
        }
        or not endpoints
        or len(endpoints) != len(set(endpoints))
        or not (match is True or operational)
        or loaded.get("actual_placement") != actual_placement_fingerprint(actual)
    ):
        return None
    return LastKnownGoodSnapshot(
        path=path,
        model_id=model_id,
        ctx=ctx,
        profile=profile,
        loaded=loaded,
        placement=placement,
        actual_allocation=actual,
    )


def _launch_endpoint(device: dict) -> str:
    raw = str(device.get("endpoint") or "").strip()
    return normalize_endpoint(raw) or raw


def _persistent_device_id(device: dict, endpoint: str) -> str:
    """Stable persistent device key; never derived from placement index."""
    normalized = normalize_endpoint(endpoint) or str(endpoint or "").strip()
    key = _launch_plan.persistent_device_key(device, normalized)
    if not key:
        raise _launch_plan.PlanValidationError(
            "RPC device is missing a persistent device key"
        )
    if "|" in key:
        prefix = key.split("|", 1)[0]
        prefix_normalized = normalize_endpoint(prefix)
        if (
            prefix_normalized
            and _launch_plan.valid_endpoint(prefix_normalized)
            and normalized
            and prefix_normalized != normalized
        ):
            raise _launch_plan.PlanValidationError(
                f"conflicting persistent device key {key!r} for endpoint {normalized!r}"
            )
    runtime_id = str(
        device.get("runtime_device_id") or device.get("runtime_id") or ""
    ).strip()
    plain_id = str(device.get("id") or "").strip()
    if runtime_id and plain_id and runtime_id.upper() != plain_id.upper():
        raise _launch_plan.PlanValidationError(
            f"conflicting runtime device ids {plain_id!r} and {runtime_id!r}"
        )
    return key


def _validate_launch_device_ids(devices: list[dict], *, require_ids: bool) -> None:
    """Reject missing, duplicate or conflicting launch device identities."""
    seen_keys: dict[str, str] = {}
    seen_ids: dict[str, str] = {}
    for index, device in enumerate(devices):
        endpoint = normalize_endpoint(
            str(device.get("endpoint") or device.get("address") or "")
        ) or str(device.get("endpoint") or "").strip()
        raw_key = _launch_plan.persistent_device_key(device, endpoint)
        if raw_key and raw_key in seen_keys:
            raise _launch_plan.PlanValidationError(
                f"duplicate persistent device key {raw_key!r} across launch slots"
            )
        key = _persistent_device_id(device, endpoint)
        if key in seen_keys:
            raise _launch_plan.PlanValidationError(
                f"duplicate persistent device key {key!r} across launch slots"
            )
        seen_keys[key] = str(index)
        rid = str(device.get("id") or "").strip()
        if not rid:
            if require_ids:
                raise _launch_plan.PlanValidationError(
                    f"RPC device at index {index} is missing an id."
                )
            continue
        normalized_id = rid.upper()
        if normalized_id in seen_ids:
            raise _launch_plan.PlanValidationError(
                f"Duplicate RPC device id {rid!r}."
            )
        seen_ids[normalized_id] = str(index)


def _placement_candidate_rows(placement: dict | None) -> list[dict]:
    if not isinstance(placement, dict):
        return []
    rows: list[dict] = []
    fields = (
        ("predicted_devices",)
        if placement.get("predicted_devices")
        else ("devices",)
    )
    for field in fields:
        for raw in placement.get(field) or []:
            if isinstance(raw, dict):
                rows.append(raw)
    return rows


def _merge_device_rows_with_placement(
    devices: list[dict], placement: dict | None
) -> list[dict]:
    """Merge placement metadata onto the ordered selected device snapshot.

    The selected device order is authoritative. Placement rows only supply
    missing fields (layers/split/memory evidence) and are never allowed to
    reorder the launch or overwrite persistent identities. Conflicting
    id/key/endpoint mappings fail closed.
    """
    placement_rows = _placement_candidate_rows(placement)
    if not placement_rows:
        merged: list[dict] = []
        for device in devices:
            row = dict(device)
            endpoint = _launch_endpoint(row)
            key = _persistent_device_id(row, endpoint)
            row["device_key"] = key
            merged.append(row)
        return merged
    by_key: dict[str, list[dict]] = {}
    by_endpoint: dict[str, list[dict]] = {}
    by_id_endpoint: dict[tuple[str, str], list[dict]] = {}
    by_id_no_endpoint: dict[str, list[dict]] = {}
    for index, row in enumerate(placement_rows):
        endpoint = _launch_endpoint(row)
        rid = str(row.get("id") or "").strip().casefold()
        if endpoint:
            if rid:
                by_id_endpoint.setdefault((endpoint, rid), []).append(row)
            try:
                key = _persistent_device_id(row, endpoint)
            except _launch_plan.PlanValidationError:
                raise
            if key:
                by_key.setdefault(key, []).append(row)
            by_endpoint.setdefault(endpoint, []).append(row)
        else:
            if rid:
                by_id_no_endpoint.setdefault(rid, []).append(row)
            else:
                raise _launch_plan.PlanValidationError(
                    f"placement row {index} is missing both endpoint and id"
                )

    merged: list[dict] = []
    for device in devices:
        base = dict(device)
        endpoint = _launch_endpoint(base)
        if not endpoint:
            raise _launch_plan.PlanValidationError(
                "launch device row is missing an endpoint"
            )
        key = _persistent_device_id(base, endpoint)
        match: dict | None = None
        candidates = by_key.get(key) or []
        if len(candidates) > 1:
            raise _launch_plan.PlanValidationError(
                f"ambiguous placement rows for persistent device key {key!r}"
            )
        if len(candidates) == 1:
            candidate = candidates[0]
            candidate_endpoint = _launch_endpoint(candidate)
            if candidate_endpoint and candidate_endpoint != endpoint:
                raise _launch_plan.PlanValidationError(
                    f"endpoint mismatch for persistent device key {key!r}: "
                    f"{endpoint!r} vs {candidate_endpoint!r}"
                )
            match = candidate
        rid = str(base.get("id") or "").strip().casefold()
        if match is None and rid:
            endpoint_candidates = by_id_endpoint.get((endpoint, rid)) or []
            if len(endpoint_candidates) > 1:
                raise _launch_plan.PlanValidationError(
                    f"ambiguous placement rows for device id {rid!r} at {endpoint!r}"
                )
            if len(endpoint_candidates) == 1:
                candidate = endpoint_candidates[0]
                candidate_key = _persistent_device_id(candidate, endpoint)
                if candidate_key != key:
                    raise _launch_plan.PlanValidationError(
                        f"conflicting id/key mapping for device id {rid!r}: "
                        f"{candidate_key!r} vs {key!r}"
                    )
                match = candidate
        if match is None and rid:
            no_endpoint = by_id_no_endpoint.get(rid) or []
            if len(no_endpoint) > 1:
                raise _launch_plan.PlanValidationError(
                    f"ambiguous placement rows for device id {rid!r}"
                )
            if len(no_endpoint) == 1:
                candidate = no_endpoint[0]
                candidate_key = _persistent_device_id(candidate, endpoint)
                if candidate_key != key:
                    raise _launch_plan.PlanValidationError(
                        f"conflicting id/key mapping for device id {rid!r}: "
                        f"{candidate_key!r} vs {key!r}"
                    )
                match = candidate
        if match is None:
            endpoint_candidates = by_endpoint.get(endpoint) or []
            if len(endpoint_candidates) == 1:
                candidate = endpoint_candidates[0]
                candidate_key = _persistent_device_id(candidate, endpoint)
                if candidate_key == key:
                    match = candidate
                elif any(
                    str(candidate.get(field) or "").strip()
                    for field in ("id", "backend_id", "device_key")
                ):
                    raise _launch_plan.PlanValidationError(
                        f"conflicting mapping for endpoint {endpoint!r}: "
                        f"{candidate_key!r} vs {key!r}"
                    )
        if match is not None:
            match_endpoint = _launch_endpoint(match)
            if match_endpoint and match_endpoint != endpoint:
                raise _launch_plan.PlanValidationError(
                    f"endpoint mismatch for persistent device key {key!r}: "
                    f"{endpoint!r} vs {match_endpoint!r}"
                )
            match_key = _persistent_device_id(match, endpoint)
            if match_key != key:
                raise _launch_plan.PlanValidationError(
                    f"conflicting persistent device key mapping: {match_key!r} vs {key!r}"
                )
            base_runtime = str(
                base.get("runtime_device_id") or base.get("runtime_id") or ""
            ).strip()
            match_runtime = str(
                match.get("runtime_device_id") or match.get("runtime_id") or ""
            ).strip()
            if base_runtime and match_runtime and base_runtime.upper() != match_runtime.upper():
                raise _launch_plan.PlanValidationError(
                    f"conflicting runtime device ids for persistent key {key!r}: "
                    f"{match_runtime!r} vs {base_runtime!r}"
                )
            combined = dict(match)
            combined.update(base)
            combined["endpoint"] = endpoint
            combined["device_key"] = key
            if combined.get("backend_id") and str(combined.get("backend_id")).strip() != key:
                raise _launch_plan.PlanValidationError(
                    f"conflicting backend_id {combined.get('backend_id')!r} for key {key!r}"
                )
            merged.append(combined)
        else:
            base["endpoint"] = endpoint
            base["device_key"] = key
            merged.append(base)
    return merged


def _normalize_enumeration_rows(
    rows: Iterable[Mapping[str, Any] | _launch_plan.PlacementObservation],
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for raw in rows or ():
        if isinstance(raw, _launch_plan.PlacementObservation):
            row = dict(raw.metadata or {})
            row.update(
                {
                    "endpoint": normalize_endpoint(raw.endpoint),
                    "endpoint_id": raw.endpoint_id,
                    "backend_id": raw.backend_id,
                    "device_key": raw.backend_id,
                    "kind": raw.kind,
                    "transport": raw.transport,
                    "free_mib": raw.free_mib,
                    "total_mib": raw.total_mib,
                    "usable_mib": raw.usable_mib,
                }
            )
            probe_id = (
                (raw.metadata or {}).get("probe_id")
                or (raw.metadata or {}).get("rpc_id")
                or (raw.metadata or {}).get("id")
            )
            if probe_id:
                row["probe_id"] = str(probe_id)
                row["id"] = str(probe_id)
        elif isinstance(raw, Mapping):
            row = dict(raw)
        else:
            continue
        endpoint = _launch_endpoint(row)
        if not endpoint:
            raise _launch_plan.PlanValidationError(
                "complete device enumeration row is missing an endpoint"
            )
        key = _persistent_device_id(row, endpoint)
        row["endpoint"] = endpoint
        row["device_key"] = key
        row["backend_id"] = key
        normalized.append(row)
    return normalized


def _prepare_launch_plan_rows(
    devices: list[dict],
    *,
    ctx: int,
    model_path: Path | str,
    tensor_split: str | None,
    placement: dict | None = None,
    schedule_mode: str = "fastest",
    model_id: str = "",
    quant: str | None = None,
    device_enumeration: Iterable[Mapping[str, Any]] | None = None,
    rpc_endpoints: Iterable[str] | None = None,
) -> tuple[_launch_plan.PlacementPlan, str, list[str], list[dict]]:
    """Adapt ordered launch devices into one validated frozen placement plan."""
    _validate_launch_device_ids([dict(device) for device in devices], require_ids=False)
    merged_rows = _merge_device_rows_with_placement(devices, placement)
    split_text = str(tensor_split or "").strip()
    adapter_rows = [dict(row) for row in merged_rows]
    if not split_text:
        parts: list[str] = []
        for row in adapter_rows:
            candidate = row.get("split")
            if candidate is None or candidate == "":
                candidate = row.get("layers")
            if candidate is None or candidate == "":
                candidate = 1
            parts.append(str(candidate))
        split_text = ",".join(parts)
    else:
        split_parts = [part.strip() for part in split_text.split(",")]
        if len(split_parts) != len(adapter_rows):
            # Let validate_plan report the cardinality mismatch explicitly
            # rather than failing earlier on an incomplete adapter row.
            for row in adapter_rows:
                if row.get("layers") is None or row.get("layers") == "":
                    row["layers"] = 1
                if row.get("split") is None or row.get("split") == "":
                    row["split"] = row["layers"]

    persistent_ids: list[str] = []
    for index, row in enumerate(adapter_rows):
        endpoint = _launch_endpoint(row)
        if not endpoint:
            raise _launch_plan.PlanValidationError(
                f"RPC device at index {index} is missing an endpoint."
            )
        persistent = _persistent_device_id(row, endpoint)
        if not persistent:
            raise _launch_plan.PlanValidationError(
                f"RPC device at index {index} is missing a persistent backend id."
            )
        plan_row = dict(row)
        plan_row["endpoint"] = endpoint
        plan_row["backend_id"] = persistent
        plan_row["device_key"] = persistent
        persistent_ids.append(persistent)
        adapter_rows[index] = plan_row

    explicit_enumeration = device_enumeration
    if explicit_enumeration is None and isinstance(placement, Mapping):
        explicit_enumeration = (
            placement.get("device_enumeration")
            or placement.get("rpc_enumeration")
            or placement.get("enumerated_devices")
        )
    if explicit_enumeration is None:
        enumeration_rows = [dict(row) for row in adapter_rows]
    else:
        enumeration_rows = _normalize_enumeration_rows(explicit_enumeration)

    included_endpoints = rpc_endpoints
    if included_endpoints is None and isinstance(placement, Mapping):
        included_endpoints = (
            placement.get("rpc_endpoints")
            or placement.get("included_endpoints")
        )
    if included_endpoints is None:
        included_list: list[str] = []
        for row in adapter_rows:
            endpoint = _launch_endpoint(row)
            if endpoint and endpoint not in included_list:
                included_list.append(endpoint)
        included_endpoints = included_list

    adapter_placement: dict[str, Any] = {
        "ok": True,
        "tensor_split": split_text,
        "predicted_devices": adapter_rows,
    }
    if isinstance(placement, dict):
        if placement.get("ok") is False:
            raise _launch_plan.PlacementPlanningError(
                str(placement.get("error") or "placement is not ok")
            )
        assumptions = placement.get("assumptions")
        if assumptions:
            adapter_placement["assumptions"] = assumptions

    try:
        resolved_ctx = int(ctx)
    except (TypeError, ValueError) as exc:
        raise _launch_plan.PlanValidationError(
            "ctx must be a positive integer"
        ) from exc
    mode = str(schedule_mode or "fastest").strip().lower()
    if mode not in VALID_SCHEDULE_MODES:
        mode = "fastest"
    request = _launch_plan.PlacementRequest(
        model_path=str(model_path),
        model_id=str(model_id or ""),
        quant=quant,
        ctx=resolved_ctx,
        schedule_mode=mode,
        # The launch adapter may be called with the compact device snapshot
        # used by existing callers, which carries ordering/split but not a
        # measured free-memory sample. Real planner rows keep their evidence;
        # the adapter marks this fallback as an explicit policy assumption.
        policy_flags={
            _launch_plan.POLICY_ALLOW_MISSING_MEMORY_EVIDENCE: True,
        },
    )
    plan = _launch_plan.placement_plan_from_dict(
        adapter_placement,
        request,
        device_enumeration=enumeration_rows,
        rpc_endpoints=included_endpoints,
    )
    return plan, split_text, persistent_ids, adapter_rows


def _compile_launch_plan_command(
    plan: _launch_plan.PlacementPlan,
    *,
    server_binary: Path | str,
    model_path: Path | str,
    ctx: int,
    extra_args: Iterable[str] = (),
) -> tuple[list[str], _launch_plan.RpcCommandPlan]:
    command_plan = _launch_plan.compile_rpc_command(
        plan,
        server_binary=str(server_binary),
        model_path=str(model_path),
        host=LLAMA_SERVER_HOST,
        port=LLAMA_SERVER_PORT,
        ctx=int(ctx),
        extra_args=[str(arg) for arg in extra_args],
    )
    _launch_plan.validate_rpc_command_plan(command_plan, plan)
    return list(command_plan.argv), command_plan


def _set_argv_flag(argv: list[str], flag: str, value: str | None) -> None:
    try:
        index = argv.index(flag)
    except ValueError:
        return
    if value is None:
        if index + 1 < len(argv):
            del argv[index:index + 2]
        else:
            del argv[index]
        return
    if index + 1 >= len(argv):
        raise _launch_plan.PlanValidationError(f"argv flag {flag} is missing its value")
    argv[index + 1] = str(value)


def _legacy_server_command_argv(
    exe: Path,
    model_path: Path,
    rpc: str,
    ctx: int,
    tensor_split: str | None,
    devices: list[dict] | None,
    debug_args: list[str],
    runtime_args: list[str],
) -> list[str]:
    """Retain the historical no-device command shape."""
    ordered = [dict(device) for device in (devices or [])]
    args = [
        str(exe),
        "-m",
        str(model_path),
        "--rpc",
        rpc,
        "--split-mode",
        "layer",
        "-ngl",
        "999",
        "-c",
        str(ctx),
        "-b",
        "128",
        "-ub",
        "64",
        "-np",
        "1",
        "--host",
        LLAMA_SERVER_HOST,
        "--port",
        str(LLAMA_SERVER_PORT),
        "--jinja",
    ]
    device_csv = offload_device_csv(rpc, ordered or None)
    if device_csv:
        args.extend(["--device", device_csv])
    if tensor_split:
        args.extend(["--tensor-split", tensor_split])
    args.extend(debug_args)
    args.extend(runtime_args)
    return args


def build_server_command(
    model_path: Path,
    rpc: str,
    ctx: int,
    tensor_split: str | None,
    devices: list[dict] | None = None,
    *,
    renumber_devices: bool = False,
    preserve_rpc: bool = False,
    device_enumeration: list[dict] | None = None,
    selected_device_keys: Iterable[str] | None = None,
) -> list[str]:
    """Build llama-server argv from one ordered device snapshot.

    ``rpc`` is the exact ordered endpoint list emitted in argv. Runtime
    ``--device`` ids come from the strict complete-enumeration resolver against
    that endpoint list; selected subsets never get fabricated local RPC0..
    ids. ``renumber_devices`` is retained only as a compatibility keyword.
    """
    del renumber_devices, preserve_rpc
    exe = _server_binary()
    ordered = [dict(device) for device in (devices or [])]
    debug_args = list(llama_debug_verbose_args())
    runtime_args = list(llama_runtime_args())
    if not ordered:
        return _legacy_server_command_argv(
            exe,
            model_path,
            rpc,
            ctx,
            tensor_split,
            None,
            debug_args,
            runtime_args,
        )

    _validate_launch_device_ids(ordered, require_ids=False)
    endpoints = _parse_rpc_endpoints(rpc)
    if device_enumeration is not None:
        enumeration_rows = [dict(row) for row in device_enumeration if isinstance(row, Mapping)]
        if selected_device_keys is not None:
            keys = {str(key).strip() for key in selected_device_keys if str(key).strip()}
            ordered = [
                row
                for row in enumeration_rows
                if _persistent_device_id(row, _launch_endpoint(row)) in keys
            ]
    else:
        enumeration_rows = [dict(row) for row in ordered]
    plan, _split_text, _persistent_ids, _adapter_rows = _prepare_launch_plan_rows(
        ordered,
        ctx=ctx,
        model_path=model_path,
        tensor_split=tensor_split,
        placement=None,
        schedule_mode="fastest",
        model_id="",
        quant=None,
        device_enumeration=enumeration_rows,
        rpc_endpoints=endpoints,
    )
    argv, _command_plan = _compile_launch_plan_command(
        plan,
        server_binary=exe,
        model_path=model_path,
        ctx=ctx,
        extra_args=[*debug_args, *runtime_args],
    )
    if not str(tensor_split or "").strip():
        _set_argv_flag(argv, "--tensor-split", None)
    return argv


def _record_admission_evidence(evidence: dict | None) -> None:
    global _admission_evidence
    with _lock:
        _admission_evidence = dict(evidence) if isinstance(evidence, dict) else evidence


def _plan_admission_rows(plan: dict[str, Any]) -> list[dict[str, Any]]:
    placement = plan.get("placement") if isinstance(plan.get("placement"), dict) else {}
    raw = (
        placement.get("predicted_devices")
        or placement.get("devices")
        or plan.get("devices")
        or []
    )
    return [dict(row) for row in raw if isinstance(row, dict)]


def _plan_has_explicit_model_sizes(plan: dict[str, Any]) -> bool:
    placement = plan.get("placement") if isinstance(plan.get("placement"), dict) else {}
    keys = (
        "model_sizes",
        "layer_bytes",
        "layer_sizes_mib",
        "tensor_sizes",
        "gguf_info",
    )
    return any(plan.get(key) is not None or placement.get(key) is not None for key in keys)


def _validate_plan_admission(
    plan: dict[str, Any],
    *,
    path: Path,
    ctx: int,
    meta: dict | None,
    phone_hosts: set[str] | None,
    allow_missing_model: bool,
) -> dict[str, Any]:
    """Run final placement admission outside any coordinator lock."""
    placement = plan.get("placement") if isinstance(plan.get("placement"), dict) else {}
    rows = _plan_admission_rows(plan)
    meta = meta or {}
    # Derive the command RPC list from the selected placement rows, not the
    # full joint-probe membership; a subset launch legitimately uses only the
    # endpoints in its predicted placement.
    selected_rpc = ""
    selected_endpoints: list[str] = []
    for row in rows:
        endpoint = normalize_endpoint(str(row.get("endpoint") or ""))
        if endpoint and endpoint not in selected_endpoints:
            selected_endpoints.append(endpoint)
    selected_rpc = ",".join(selected_endpoints)
    kwargs: dict[str, Any] = {
        "devices": rows,
        "placement": placement,
        "model_path": path,
        "tensor_split": plan.get("tensor_split") or placement.get("tensor_split"),
        "rpc": selected_rpc or None,
        "ctx": int(ctx),
        "kv_mib": placement.get("kv_mib"),
        "approx_params": meta.get("approx_params"),
        "phone_hosts": phone_hosts,
        "allow_missing_model": allow_missing_model,
        "coordinator_memory": placement.get("coordinator_memory"),
        "load_mtp": placement.get("load_mtp"),
    }
    if not Path(path).is_file() or placement.get("kv_source") == "explicit":
        kwargs["kv_mib"] = placement.get("kv_mib")
    for key in (
        "model_sizes",
        "gguf_info",
        "layer_bytes",
        "layer_sizes_mib",
        "tensor_sizes",
    ):
        value = plan.get(key)
        if value is None:
            value = placement.get(key)
        if value is not None:
            kwargs[key] = value
    return _memory_admission.validate_launch_admission(**kwargs)


# Keep the historical distributed.* API stable while routing calls through the
# focused evidence module.
validate_launch_admission = _memory_admission.validate_launch_admission
AdmissionError = _memory_admission.AdmissionError
parse_actual_allocation = _placement_evidence.parse_actual_allocation
placement_match = _placement_evidence.placement_match
placement_verification = _placement_evidence.placement_verification
_coerce_split_part = _placement_evidence._coerce_split_part
_device_layer_count = _placement_evidence._device_layer_count
_splits_equivalent = _placement_evidence._splits_equivalent


def refresh_actual_allocation() -> dict | None:
    """Re-parse allocation logs into _actual_allocation (call under or outside lock).

    Never erase stronger runtime evidence (for example runtime_process_allocation
    evidence from /proc command line + model buffers) just because the legacy
    log-line parser found nothing on a newer llama.cpp build.
    """
    global _actual_allocation
    with _lock:
        lines = list(_allocation_lines) + list(_log_lines)
        placement = dict(_placement) if isinstance(_placement, dict) else None
    parsed = parse_actual_allocation(lines, placement=placement)
    with _lock:
        current = _actual_allocation
        if parsed is not None:
            current_source = str((current or {}).get("source") or "")
            if current is None or current_source != "runtime_log":
                parsed = dict(parsed)
                parsed.setdefault("observed_at", time.time())
                _actual_allocation = parsed
                current = parsed
        elif current is not None:
            parsed = current
        return current


def runtime_process_allocation(pid: int | None, predicted: dict | None) -> dict | None:
    """Read the live coordinator command line as runtime placement evidence.

    The command line is only promoted when every generated flag (--rpc,
    --device, --tensor-split) agrees with the strict complete-enumeration
    resolution of the predicted persistent device slots. Model/KV/compute
    buffer log lines use per-endpoint LOCAL RPC indices and are mapped through
    the complete enumeration (endpoint + local index -> global runtime id ->
    persistent device key). Tensor-split weights are retained only as planned
    configuration and never copied into observed layer counts. Exact layer
    placement is recorded only when explicit runtime layer-assignment lines are
    present for every selected device.
    """
    if not isinstance(pid, int) or pid <= 0 or not isinstance(predicted, dict):
        return None
    try:
        if os.name == "nt":
            probe = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').CommandLine",
                ],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            command = (probe.stdout or "").strip()
        else:
            command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except (OSError, subprocess.SubprocessError):
        return None
    rpc_match = re.search(r"(?:^|\s)--rpc\s+([^\s]+)", command)
    device_match = re.search(r"(?:^|\s)--device\s+([^\s]+)", command)
    split_match = re.search(r"(?:^|\s)--tensor-split\s+([^\s]+)", command)
    if not rpc_match or not device_match or not split_match:
        return None
    try:
        rpc_endpoints = _parse_rpc_endpoints(rpc_match.group(1))
    except _launch_plan.PlanValidationError:
        return None
    device_ids = [item.strip() for item in device_match.group(1).split(",") if item.strip()]
    split_values = [item.strip() for item in split_match.group(1).split(",") if item.strip()]
    if not device_ids or len(device_ids) != len(split_values):
        return None
    try:
        planned_parts = [
            _placement_evidence._coerce_split_part(value) for value in split_values
        ]
    except ValueError:
        return None
    raw_predicted_devices = (
        predicted.get("predicted_devices") or predicted.get("devices") or []
    )
    predicted_devices = [
        dict(row) for row in raw_predicted_devices if isinstance(row, Mapping)
    ]
    if not predicted_devices:
        return None
    raw_enumeration = (
        predicted.get("device_enumeration")
        or predicted.get("rpc_enumeration")
        or predicted.get("enumerated_devices")
    )
    if not raw_enumeration:
        return None
    enumeration_rows = [
        dict(row) for row in raw_enumeration if isinstance(row, Mapping)
    ]
    predicted_rpc = predicted.get("rpc_endpoints") or predicted.get("included_endpoints")
    if isinstance(predicted_rpc, str):
        predicted_rpc_values = [
            normalize_endpoint(part.strip())
            for part in predicted_rpc.split(",")
            if part.strip()
        ]
    elif isinstance(predicted_rpc, Iterable):
        predicted_rpc_values = [
            normalize_endpoint(str(item))
            for item in predicted_rpc
            if str(item).strip()
        ]
    else:
        predicted_rpc_values = []
    if predicted_rpc_values and tuple(predicted_rpc_values) != rpc_endpoints:
        return None
    try:
        resolution = _launch_plan.resolve_rpc_device_ids(
            predicted_devices, enumeration_rows, rpc_endpoints
        )
    except _launch_plan.PlanValidationError:
        return None
    predicted_runtime = predicted.get("runtime_device_ids")
    if isinstance(predicted_runtime, (list, tuple)) and predicted_runtime:
        if tuple(str(item) for item in predicted_runtime) != resolution.runtime_device_ids:
            return None
    for pred_row, resolved in zip(predicted_devices, resolution.devices):
        declared = str(pred_row.get("runtime_device_id") or "").strip()
        if declared and declared != str(resolved["runtime_device_id"]):
            return None
    predicted_split = str(predicted.get("tensor_split") or "").replace(" ", "")
    observed_split = ",".join(str(value) for value in split_values)
    if tuple(device_ids) != resolution.runtime_device_ids:
        return None
    if predicted_split != observed_split:
        if not _placement_evidence._splits_equivalent(
            predicted_split, observed_split
        ):
            return None

    with _lock:
        log_lines = list(_allocation_lines) + list(_log_lines)

    # Explicit layer observations (if any) come only from runtime layer log
    # lines, never from --tensor-split weights or buffer sizes.
    layer_rows_by_key: dict[str, dict[str, Any]] = {}
    parsed_layers = _placement_evidence.parse_actual_allocation(
        log_lines, placement=predicted
    )
    if isinstance(parsed_layers, dict):
        for row in parsed_layers.get("devices") or []:
            if not isinstance(row, Mapping):
                continue
            key = str(row.get("device_key") or "").strip()
            if key:
                layer_rows_by_key[key] = dict(row)

    buffer_re = re.compile(
        r"(?:load_tensors|llama_kv_cache|sched_reserve):\s+(RPC\d+)\[([^\]]+)\]\s+"
        r"(model|KV|compute) buffer size\s*=\s*([0-9.]+)\s*MiB",
        re.IGNORECASE,
    )
    rows_by_endpoint: dict[str, list[dict[str, Any]]] = {}
    for row in resolution.enumeration:
        endpoint = normalize_endpoint(str(row.get("endpoint") or ""))
        rows_by_endpoint.setdefault(endpoint, []).append(dict(row))
    observed_buffers: dict[str, dict[str, Any]] = {}
    for line in log_lines:
        match = buffer_re.search(line)
        if not match:
            continue
        local_id, endpoint_raw, kind, amount = match.groups()
        endpoint = normalize_endpoint(endpoint_raw)
        if endpoint not in rows_by_endpoint:
            return None
        index_match = re.match(r"^RPC(\d+)$", local_id, re.IGNORECASE)
        if not index_match:
            return None
        local_index = int(index_match.group(1))
        endpoint_rows = rows_by_endpoint[endpoint]
        if local_index < 0 or local_index >= len(endpoint_rows):
            return None
        enum_row = endpoint_rows[local_index]
        device_key = str(enum_row.get("device_key") or "")
        if not device_key:
            return None
        entry = observed_buffers.setdefault(
            device_key,
            {"local_id": local_id, "endpoint": endpoint},
        )
        field = {
            "model": "observed_model_mib",
            "kv": "observed_kv_mib",
            "compute": "observed_compute_mib",
        }[str(kind).strip().lower()]
        if entry.get(field) is not None and abs(float(entry[field]) - float(amount)) > 1e-9:
            return None
        entry[field] = float(amount)
    expected_keys = list(resolution.device_keys)
    if set(observed_buffers.keys()) != set(expected_keys):
        return None
    devices: list[dict[str, Any]] = []
    for placement_index, (resolved, planned_part) in enumerate(
        zip(resolution.devices, planned_parts)
    ):
        device_key = str(resolved["device_key"])
        runtime_id = str(resolved["runtime_device_id"])
        if runtime_id != device_ids[placement_index]:
            return None
        buffers = observed_buffers[device_key]
        layer_row = layer_rows_by_key.get(device_key) or {}
        observed_layers = (
            layer_row.get("observed_layers")
            if layer_row.get("layers_observed") is True
            else None
        )
        row: dict[str, Any] = {
            "id": runtime_id,
            "runtime_device_id": runtime_id,
            "device_key": device_key,
            "backend_id": device_key,
            "endpoint": normalize_endpoint(str(resolved["endpoint"])),
            "placement_index": placement_index,
            "local_device_id": str(buffers.get("local_id") or ""),
            "planned_split": planned_part,
            "observed_layers": observed_layers,
            "layers_observed": observed_layers is not None,
            # Compatibility alias; stays None unless explicitly observed.
            "layers": observed_layers,
            "observed_model_mib": buffers.get("observed_model_mib"),
            "observed_kv_mib": buffers.get("observed_kv_mib"),
            "observed_compute_mib": buffers.get("observed_compute_mib"),
        }
        if row["observed_model_mib"] is not None:
            row["model_mib"] = row["observed_model_mib"]
        if observed_layers is not None:
            if layer_row.get("layer_range") is not None:
                row["layer_range"] = list(layer_row["layer_range"])
        devices.append(row)
    layers_observed = bool(devices) and all(
        row["layers_observed"] for row in devices
    )
    memory_observed = any(
        row.get(field) is not None
        for row in devices
        for field in (
            "observed_model_mib",
            "observed_kv_mib",
            "observed_compute_mib",
        )
    )
    return {
        "tensor_split": observed_split,
        "planned_split": planned_parts,
        "devices": devices,
        "source": "runtime_log",
        "device_observed": True,
        "layers_observed": layers_observed,
        "memory_observed": memory_observed,
        "evidence": "live_coordinator_command_line_and_device_buffers",
        "evidence_kind": "exact_layers" if layers_observed else "device_memory_buffers",
        "rpc_endpoints": list(rpc_endpoints),
        "command": command,
        "observed_at": time.time(),
        "process": {"pid": pid},
    }


def _finalize_diag_session(
    exit_code: int | None,
    *,
    reason: str = "exit",
    rpc_devices: list[dict] | None = None,
) -> None:
    global _diag_session
    session = _diag_session
    if session is None:
        return
    devices = rpc_devices
    if devices is None and _refresh_rpc_cb is not None:
        try:
            devices = _refresh_rpc_cb(force=True)
        except Exception:  # noqa: BLE001
            devices = None
    try:
        session.finalize(exit_code, log_tail(200), rpc_devices=devices, reason=reason)
    except OSError:
        pass
    _diag_session = None


def _coordinator_observation() -> dict[str, Any]:
    """Non-blocking snapshot of the owned coordinator child for stall telemetry."""
    with _lock:
        proc = _proc
        ready = bool(_ready)
        error = _error
        active = dict(_active_deployment) if isinstance(_active_deployment, dict) else None
    pid: int | None = None
    alive: bool | None = None
    running: bool | None = None
    state = "unknown"
    exit_code: int | None = None
    if proc is not None:
        raw_pid = getattr(proc, "pid", None)
        if isinstance(raw_pid, int) and not isinstance(raw_pid, bool) and raw_pid > 0:
            pid = raw_pid
        try:
            code = proc.poll()
        except Exception:  # noqa: BLE001 - poll failures are unknown state
            code = None
            state = "unknown"
        else:
            if code is None:
                alive = True
                running = True
                state = "running"
            else:
                alive = False
                running = False
                state = "exited"
                if isinstance(code, int) and not isinstance(code, bool):
                    exit_code = int(code)
    else:
        alive = False
        running = False
        state = "missing"
    return {
        "alive": alive,
        "running": running,
        "state": state,
        "pid": pid,
        "exit_code": exit_code,
        "ready": ready,
        "error": error,
        "observed": True,
        "source": "live_process",
        "deployment_id": (active or {}).get("deployment_id"),
        "process_started_at": (active or {}).get("started_at"),
    }


def _append_log(line: str) -> None:
    global _ready, _actual_allocation
    stripped = line.rstrip()
    if not stripped:
        return
    monitor = _load_progress_monitor
    if monitor is not None:
        try:
            if monitor.active:
                monitor.record_log_line(stripped)
        except Exception:  # noqa: BLE001 - telemetry must never break log tail
            pass
    diag = _diag_session
    if diag is not None:
        try:
            diag.append_log_line(stripped)
        except OSError:
            pass
    with _lock:
        _log_lines.append(stripped)
        if len(_log_lines) > 200:
            _log_lines[:] = _log_lines[-200:]
        if ALLOCATION_RE.search(stripped):
            _allocation_lines.append(stripped)
            if len(_allocation_lines) > 80:
                _allocation_lines[:] = _allocation_lines[-80:]
            # Incremental best-effort refresh when allocation-ish lines appear.
            # Only attach evidence to an active process; logs from a failed
            # attempt remain in the log tail for diagnostics but must never
            # resurrect active runtime placement after cleanup.
            if _proc is not None:
                parsed = parse_actual_allocation(
                    _allocation_lines,
                    placement=dict(_placement) if isinstance(_placement, dict) else None,
                )
                if parsed:
                    parsed = dict(parsed)
                    parsed.setdefault("observed_at", time.time())
                    _actual_allocation = parsed
        if READINESS_RE.search(stripped):
            _ready = True


def _log_reader(stream) -> None:
    try:
        for raw in iter(stream.readline, ""):
            _append_log(raw)
    except OSError:
        return
    finally:
        try:
            stream.close()
        except OSError:
            pass


def _poll_health(
    timeout: float,
    cancel_check: Callable[[], bool] | None = None,
) -> bool:
    global _ready
    monitor = _active_load_wait_monitor
    wait_clock = monitor.wait_clock if monitor is not None else time.monotonic
    sleep_fn = monitor.sleep if monitor is not None else time.sleep
    deadline = wait_clock() + timeout
    url = f"{llama_base_url()}/health"
    def _wait_coordinator_state() -> dict[str, Any]:
        if monitor is None:
            return _coordinator_observation()
        provider = getattr(monitor, "_coordinator_provider", None) or _coordinator_observation
        try:
            value = provider()
            if isinstance(value, Mapping):
                return dict(value)
        except Exception as exc:  # noqa: BLE001
            return {
                "provider_error": f"{type(exc).__name__}: {exc}"[:200],
                "source": "provider_error",
            }
        return _coordinator_observation()

    while wait_clock() < deadline:
        if cancel_check is not None and cancel_check():
            if monitor is not None:
                try:
                    monitor.note_cancel_requested()
                except Exception:  # noqa: BLE001
                    pass
            return False
        with _lock:
            if _ready:
                if monitor is not None:
                    try:
                        monitor.observe_health(status_code=200, detail="ready")
                        monitor.set_stage(_load_lifecycle.STAGE_READY, "Model is ready.")
                    except Exception:  # noqa: BLE001
                        pass
                return True
        health_status: int | None = None
        probe_error: str | None = None
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                health_status = getattr(resp, "status", None)
                if health_status == 200:
                    with _lock:
                        _ready = True
                    if monitor is not None:
                        try:
                            monitor.observe_health(status_code=200, detail="healthy")
                            monitor.set_stage(_load_lifecycle.STAGE_READY, "Model is ready.")
                        except Exception:  # noqa: BLE001
                            pass
                    return True
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            probe_error = f"{type(exc).__name__}: {exc}"[:200]
        with _lock:
            proc = _proc
            proc_gone = proc is None or proc.poll() is not None
        if proc_gone:
            if monitor is not None:
                try:
                    if proc is not None:
                        monitor.sample(
                            coordinator_state=_wait_coordinator_state()
                        )
                except Exception:  # noqa: BLE001
                    pass
            return False
        if monitor is not None:
            try:
                if health_status is not None:
                    try:
                        monitor.observe_health(
                            status_code=int(health_status), detail=None
                        )
                    except (TypeError, ValueError):
                        pass
                elif probe_error is not None:
                    monitor.observe_health(
                        state=_load_progress.HEALTH_UNREACHABLE,
                        detail=probe_error,
                    )
                outcome = monitor.on_wait_tick(
                    coordinator_state=_wait_coordinator_state()
                )
                if outcome == "stalled":
                    return False
            except Exception:  # noqa: BLE001 - telemetry must not break readiness wait
                pass
        sleep_fn(monitor.poll_interval_s if monitor is not None else 0.4)
    if monitor is not None:
        try:
            monitor.sample(coordinator_state=_wait_coordinator_state())
        except Exception:  # noqa: BLE001
            pass
    return False


def server_healthy() -> bool:
    try:
        with urllib.request.urlopen(f"{llama_base_url()}/health", timeout=2) as resp:
            return resp.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def reset_deployment_for_tests() -> None:
    global _inference_active, _last_exit_noted, _joint_list_devices_cb
    global _admission_evidence, _canary_evidence, _active_deployment, _load_diagnostics
    global _load_progress_monitor, _active_load_wait_monitor
    with _lock:
        _admission_evidence = None
        _canary_evidence = None
        _active_deployment = None
        _load_diagnostics = None
        _load_progress_monitor = None
        _active_load_wait_monitor = None
    with _deployment_lock:
        _deployment.clear()
        _deployment.update(
            {
                "state": "HEALTHY",
                "last_error": None,
                "restart_attempts": 0,
                "max_restart_attempts": MAX_RESTART_ATTEMPTS,
                "circuit_open": False,
                "next_restart_at": 0.0,
                "last_failure_at": 0.0,
                "backoff_sec": 0.0,
            }
        )
    _inference_active = 0
    _last_exit_noted = None
    _joint_list_devices_cb = None


def _reset_deployment_healthy() -> None:
    with _deployment_lock:
        _deployment["state"] = "HEALTHY"
        _deployment["last_error"] = None
        _deployment["restart_attempts"] = 0
        _deployment["circuit_open"] = False
        _deployment["next_restart_at"] = 0.0
        _deployment["backoff_sec"] = 0.0


def inference_active_count() -> int:
    return _inference_active


def _inference_enter() -> None:
    global _inference_active
    with _lock:
        _inference_active += 1


def _inference_exit() -> None:
    global _inference_active
    with _lock:
        _inference_active = max(0, _inference_active - 1)


class inference_session:
    """Mark cluster inference active for watchdog COMPUTING state."""

    def __enter__(self) -> inference_session:
        _inference_enter()
        return self

    def __exit__(self, *_args: object) -> None:
        _inference_exit()


def _sync_deployment_process_state() -> None:
    global _last_exit_noted
    with _lock:
        proc = _proc
        loaded = dict(_loaded) if _loaded else None
        was_ready = _ready
    if proc is None:
        return
    code = proc.poll()
    if code is None:
        return
    if _last_exit_noted == proc.pid:
        return
    _last_exit_noted = proc.pid
    note_llama_process_exit(exit_code=code, was_ready=was_ready, loaded=loaded)


def _schedule_restart_backoff_locked() -> None:
    """Caller must hold _deployment_lock."""
    attempt = int(_deployment.get("restart_attempts") or 0)
    backoff = min(120.0, RESTART_BACKOFF_BASE * (2 ** max(0, attempt - 1)))
    _deployment["backoff_sec"] = backoff
    _deployment["next_restart_at"] = time.time() + backoff


def note_inference_failure(reason: str) -> None:
    """Record chat/load failure; never triggers Ollama fallback."""
    healthy = server_healthy()
    with _deployment_lock:
        _deployment["last_error"] = reason
        _deployment["last_failure_at"] = time.time()
        if healthy:
            _deployment["state"] = "DEGRADED"
        else:
            _deployment["restart_attempts"] = int(_deployment.get("restart_attempts") or 0) + 1
            if _deployment["restart_attempts"] >= MAX_RESTART_ATTEMPTS:
                _deployment["state"] = "FAILED"
                _deployment["circuit_open"] = True
            else:
                _deployment["state"] = "DEGRADED"
        _schedule_restart_backoff_locked()


def quarantined_worker_endpoint() -> str | None:
    """Return a quarantined worker from the currently loaded launch snapshot."""
    try:
        import worker_states
    except ImportError:
        return None
    with _lock:
        membership = dict(_launch_membership) if _launch_membership else {}
    endpoints = list(membership.get("endpoints") or [])
    for row in worker_states.snapshot():
        endpoint = str(row.get("endpoint") or "")
        if row.get("state") == worker_states.QUARANTINED and (
            not endpoints or endpoint in endpoints
        ):
            return endpoint
    return None


def build_recovery_deps(
    last_known_good: LastKnownGoodSnapshot | None = None,
):
    """Bind the recovery state machine to the active llama.cpp deployment."""
    import recovery

    if last_known_good is not None:
        loaded = deepcopy(last_known_good.loaded)
        membership = deepcopy(last_known_good.profile)
        devices = [dict(row) for row in membership.get("devices") or []]
        placement_snapshot = deepcopy(last_known_good.placement)
    else:
        with _lock:
            loaded = dict(_loaded) if _loaded else {}
            membership = dict(_launch_membership) if _launch_membership else {}
            devices = [dict(row) for row in membership.get("devices") or []]
            placement_snapshot = dict(_placement) if _placement else {}
    with _lock:
        refresh_rpc = _refresh_rpc_cb
        joint_probe = _joint_list_devices_cb
    model_path = str(loaded.get("path") or "")
    model_id = str(loaded.get("id") or "")
    ctx = int(loaded.get("ctx") or 2048)
    schedule_mode = str(loaded.get("schedule_mode") or SCHEDULE_MODE)

    def fresh_devices(endpoints: list[str]) -> list[dict]:
        current = devices
        if refresh_rpc is not None:
            try:
                try:
                    refreshed = refresh_rpc(force=True)
                except TypeError:
                    refreshed = refresh_rpc()
                if isinstance(refreshed, list) and refreshed:
                    current = [dict(row) for row in refreshed if isinstance(row, dict)]
            except Exception:
                pass
        allowed = {normalize_endpoint(ep) for ep in endpoints}
        return [
            row
            for row in current
            if normalize_endpoint(str(row.get("endpoint") or "")) in allowed
            and row.get("worker") != "down"
            and row.get("online") is not False
        ]

    def calculate(endpoints: list[str], rows: list[dict] | None = None) -> dict[str, Any]:
        current = fresh_devices(endpoints) if rows is None else rows
        if not current:
            return {"ok": False, "error": "no online devices remain in the validated core"}
        try:
            weight = model_file_mib(Path(model_path))
        except OSError:
            weight = float(placement_snapshot.get("weight_mib") or 0.0)
        meta = _meta_for_path(Path(model_path)) if model_path else {}
        result = estimate_placement(
            current,
            weight,
            ctx,
            meta.get("approx_params"),
            set(),
            mode=schedule_mode,
            online_endpoints={
                normalize_endpoint(str(row.get("endpoint") or ""))
                for row in current
                if row.get("endpoint")
            },
            model_path=model_path or None,
            min_devices=1,
        )
        return result

    def capture_diagnostics(**kwargs: Any) -> dict[str, Any]:
        with _lock:
            proc = _proc
            pid = proc.pid if proc is not None else None
        return {
            "ok": True,
            "failed_endpoint": kwargs.get("failed_endpoint"),
            "loss_phase": kwargs.get("loss_phase"),
            "model_path": model_path or None,
            "coordinator_pid": pid,
            "log_tail": log_tail(50),
        }

    def check_capacity(*, endpoints: list[str], **_kwargs: Any) -> dict[str, Any]:
        return calculate(endpoints)

    def recalculate_placement(*, endpoints: list[str], **_kwargs: Any) -> dict[str, Any]:
        return calculate(endpoints)

    def reload_coordinator(
        *,
        endpoints: list[str],
        placement: dict[str, Any],
        ctx: int,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        if not model_path or refresh_rpc is None or joint_probe is None:
            return {
                "ok": False,
                "error": "active model or joint RPC probe is unavailable for recovery",
            }
        try:
            unload()
            name, _original_endpoints = _profile_name_and_endpoints(membership)
            reduced_profile = {
                "name": name,
                "endpoints": list(endpoints),
            }
            load_model(
                model_path,
                ctx,
                rpc_targets=lambda: ",".join(endpoints),
                refresh_rpc=refresh_rpc,
                phone_hosts=set(),
                wait_timeout=600,
                schedule_mode=schedule_mode,
                max_retries=0,
                joint_list_devices=joint_probe,
                profile=reduced_profile,
            )
            # load_model recalculates placement from fresh device memory; it
            # can legitimately pick a different split than the pre-reload
            # estimate. Verify the reload against the plan actually launched.
            with _lock:
                launched_placement = deepcopy(_placement) if _placement else None
            if (
                isinstance(placement, dict)
                and isinstance(launched_placement, dict)
                and (launched_placement.get("predicted_devices") or launched_placement.get("devices"))
            ):
                placement.clear()
                placement.update(launched_placement)
            return {"ok": True, "message": "validated core reload completed"}
        except Exception as exc:  # noqa: BLE001 — recovery reports actionable stop
            return {"ok": False, "error": str(exc)}

    def run_canary(**_kwargs: Any) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{llama_base_url()}/completion",
            data=json.dumps(
                {"prompt": "Reply with one word.", "n_predict": 1, "temperature": 0}
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = json.loads(response.read().decode(errors="replace"))
            text = str(payload.get("content") or "").strip()
            return {
                "ok": response.status == 200 and bool(text),
                "detail": "canary completion received" if text else "empty canary completion",
            }
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "detail": str(exc)}

    def verify_placement(candidate: dict[str, Any]) -> bool:
        refresh_actual_allocation()
        with _lock:
            actual = dict(_actual_allocation) if _actual_allocation else None
        return placement_match(candidate, actual) is True

    return recovery.RecoveryDeps(
        capture_diagnostics=capture_diagnostics,
        check_capacity=check_capacity,
        recalculate_placement=recalculate_placement,
        reload_coordinator=reload_coordinator,
        run_canary=run_canary,
        health_check=server_healthy,
        verify_placement=verify_placement,
    )


def recover_worker_loss(
    *,
    failed_endpoint: str,
    loss_phase: str,
    deps: Any = None,
    failed_name: str | None = None,
    generation_active: bool = False,
    session_id: str | None = None,
    conversation_messages: list[dict[str, Any]] | None = None,
    partial_assistant_text: str | None = None,
    last_known_good: LastKnownGoodSnapshot | None = None,
) -> dict[str, Any]:
    """Run bounded worker recovery and synchronize coordinator health state."""
    import recovery

    if last_known_good is not None:
        loaded = deepcopy(last_known_good.loaded)
        membership = deepcopy(last_known_good.profile)
        devices = [dict(row) for row in membership.get("devices") or []]
        active_endpoints = list(membership.get("endpoints") or [])
        profile_name, profile_endpoints = _profile_name_and_endpoints(membership)
        if LaunchProfile is not None:
            core_profile = LaunchProfile(
                name=profile_name,
                endpoints=tuple(profile_endpoints),
                members=tuple(membership.get("members") or ()),
            )
        else:
            core_profile = profile_endpoints
        deps = deps or build_recovery_deps(last_known_good)
    else:
        with _lock:
            loaded = dict(_loaded) if _loaded else {}
            membership = dict(_launch_membership) if _launch_membership else {}
            devices = [dict(row) for row in membership.get("devices") or []]
            active_endpoints = list(
                membership.get("endpoints") or loaded.get("endpoints") or []
            )
        core_profile = get_core_profile() if get_core_profile is not None else None
        deps = deps or build_recovery_deps()
    result = recovery.handle_worker_loss(
        failed_endpoint=failed_endpoint,
        loss_phase=loss_phase,
        deps=deps,
        failed_name=failed_name,
        model_id=(
            last_known_good.model_id
            if last_known_good is not None
            else str(loaded.get("id") or "") or None
        ),
        model_path=(
            last_known_good.path
            if last_known_good is not None
            else str(loaded.get("path") or "") or None
        ),
        ctx=(
            last_known_good.ctx
            if last_known_good is not None
            else int(loaded.get("ctx") or 2048)
        ),
        core_profile=core_profile,
        active_endpoints=active_endpoints,
        devices=devices,
        generation_active=generation_active,
        session_id=session_id,
        conversation_messages=conversation_messages,
        partial_assistant_text=partial_assistant_text,
    )
    if result.get("accepting_requests"):
        _reset_deployment_healthy()
    else:
        with _deployment_lock:
            _deployment["state"] = "FAILED"
            _deployment["circuit_open"] = True
            _deployment["last_error"] = result.get("reason")
            _deployment["last_failure_at"] = time.time()
    return result


def note_llama_process_exit(
    *,
    exit_code: int | None,
    was_ready: bool,
    loaded: dict | None,
) -> None:
    detail = f"llama-server exited ({exit_code})"
    if was_ready and loaded:
        detail = f"llama-server died during deployment ({exit_code})"
    with _deployment_lock:
        _deployment["last_error"] = detail
        _deployment["last_failure_at"] = time.time()
        _deployment["restart_attempts"] = int(_deployment.get("restart_attempts") or 0) + 1
        if _deployment["restart_attempts"] >= MAX_RESTART_ATTEMPTS:
            _deployment["state"] = "FAILED"
            _deployment["circuit_open"] = True
        else:
            _deployment["state"] = "DEGRADED"
        _schedule_restart_backoff_locked()


def restart_plan() -> dict[str, Any]:
    """Bounded restart helper stub — describes the next step without auto-loading large models."""
    with _lock:
        loaded = dict(_loaded) if _loaded else None
        rpc_fn = _rpc_used
    with _deployment_lock:
        dep = dict(_deployment)
    if dep.get("circuit_open"):
        return {"action": "none", "reason": "circuit_open", **dep}
    now = time.time()
    next_at = float(dep.get("next_restart_at") or 0.0)
    if next_at > now:
        return {
            "action": "wait",
            "reason": "backoff",
            "retry_in_sec": round(next_at - now, 1),
            **dep,
        }
    if not loaded:
        return {"action": "none", "reason": "nothing_loaded", **dep}
    path = str(loaded.get("path") or "")
    auto_ok = False
    if path:
        try:
            auto_ok = Path(path).stat().st_size <= AUTO_RELOAD_MAX_BYTES
        except OSError:
            auto_ok = False
    return {
        "action": "reload_stub" if auto_ok else "manual_reload_required",
        "reason": "safe_tiny_model" if auto_ok else "large_model_needs_operator",
        "model_path": path or None,
        "rpc": rpc_fn,
        "auto_reload_enabled": auto_ok,
        **dep,
    }


def deployment_status() -> dict[str, Any]:
    _sync_deployment_process_state()
    with _deployment_lock:
        return dict(_deployment)


def _orphan_props() -> dict | None:
    """Read /props from a llama-server we did not spawn (e.g. test script)."""
    try:
        with urllib.request.urlopen(f"{llama_base_url()}/props", timeout=3) as resp:
            raw = resp.read().decode(errors="replace")
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        return None


def _model_label(meta: dict | None, path_hint: str = "") -> str:
    if not meta:
        return path_hint
    return str(meta.get("name") or meta.get("id") or meta.get("filename") or path_hint or "")


def _clear_active_runtime_state_locked(*, clear_logs: bool = False) -> None:
    """Clear every field that could be mistaken for active inference placement.

    Logs and the last structured load diagnostics are intentionally preserved
    separately from active placement state.
    """
    global _active_deployment, _canary_evidence, _error, _launch_membership
    global _loaded, _placement, _ready, _rpc_used, _schedule_mode
    global _tensor_split, _actual_allocation
    _ready = False
    _loaded = None
    _placement = None
    _actual_allocation = None
    _tensor_split = None
    _rpc_used = None
    _schedule_mode = None
    _launch_membership = None
    _canary_evidence = None
    _active_deployment = None
    if clear_logs:
        _log_lines.clear()
        _allocation_lines.clear()


def _cleanup_incomplete_process() -> dict[str, Any]:
    """Terminate a failed/partial llama-server and clear active placement.

    Returns structured cleanup diagnostics (pid/reason/exit_code) so callers
    can preserve the failed attempt in deployment history.  Log tail and
    failed-attempt diagnostics remain available; active placement fields are
    cleared so APIs/UI never report old inference after a failed load.
    """
    global _proc, _log_thread
    with _lock:
        proc = _proc
        _proc = None
        ready_was = bool(_ready)
        pid = getattr(proc, "pid", None) if proc is not None else None
    cleanup: dict[str, Any] = {
        "pid": pid,
        "reason": "no_process",
        "exit_code": None,
        "was_ready": ready_was,
        "process_gone": True,
    }
    if proc is not None:
        exit_code: int | None = None
        try:
            code = proc.poll()
            if code is not None:
                exit_code = code
                cleanup["reason"] = "exited_before_cleanup"
            else:
                proc.terminate()
                try:
                    exit_code = proc.wait(timeout=10)
                    cleanup["reason"] = "terminated"
                except subprocess.TimeoutExpired:
                    proc.kill()
                    exit_code = proc.wait(timeout=5)
                    cleanup["reason"] = "killed"
        except OSError:
            cleanup["reason"] = "cleanup_error"
        cleanup["exit_code"] = exit_code
        try:
            cleanup["process_gone"] = proc.poll() is not None
        except Exception:  # noqa: BLE001 - verification poll failure is not gone
            cleanup["process_gone"] = False
        _finalize_diag_session(exit_code, reason="cleanup")
        if _log_thread and _log_thread.is_alive():
            _log_thread.join(timeout=2)
    with _lock:
        _log_thread = None
        # Keep logs from the failed attempt for diagnostics, but never keep
        # stale active placement/loaded/process evidence.
        _clear_active_runtime_state_locked(clear_logs=False)
    _clear_persisted_coordinator_state()
    return cleanup


def unload() -> str:
    """Stop the active coordinator and clear all active placement evidence."""
    global _proc, _log_thread, _error
    with _lock:
        proc = _proc
        _proc = None
    if proc is None:
        with _lock:
            _clear_active_runtime_state_locked(clear_logs=False)
            _error = None
        _clear_persisted_coordinator_state()
        return "llama-server is not running."
    exit_code: int | None = None
    try:
        proc.terminate()
        exit_code = proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        exit_code = proc.wait(timeout=5)
    except OSError:
        pass
    _finalize_diag_session(exit_code, reason="unload")
    if _log_thread and _log_thread.is_alive():
        _log_thread.join(timeout=2)
    with _lock:
        _log_thread = None
        _clear_active_runtime_state_locked(clear_logs=True)
        _error = None
    _clear_persisted_coordinator_state()
    return "llama-server stopped."


def _start_server_process(
    path: Path,
    rpc: str,
    ctx: int,
    tensor_split: str | None,
    placement: dict,
    meta: dict,
    schedule_mode: str,
    devices: list[dict] | None = None,
    membership: dict | None = None,
    phone_hosts: set[str] | None = None,
) -> None:
    global _proc, _log_thread, _ready, _error, _loaded, _placement
    global _tensor_split, _rpc_used, _actual_allocation, _schedule_mode
    global _launch_membership, _diag_session, _admission_evidence, _active_deployment
    if _diag_session is not None:
        _finalize_diag_session(None, reason="superseded")
    raw_snapshot = [
        dict(device)
        for device in (devices or (membership or {}).get("devices") or [])
    ]
    # Complete enumeration covers every device at every included endpoint
    # (including unselected backends) in endpoint/within-endpoint order. For a
    # joint launch membership devices are authoritative; placement may carry
    # the same complete enumeration explicitly.
    complete_enumeration: list[dict] | None = None
    if isinstance(placement, dict):
        raw_enum = (
            placement.get("device_enumeration")
            or placement.get("rpc_enumeration")
        )
        if raw_enum:
            complete_enumeration = [
                dict(row) for row in raw_enum if isinstance(row, Mapping)
            ]
    if complete_enumeration is None and isinstance(membership, dict):
        membership_devices = membership.get("devices")
        if membership_devices:
            complete_enumeration = [
                dict(row) for row in membership_devices if isinstance(row, Mapping)
            ]
    if complete_enumeration is None and isinstance(placement, dict):
        placement_rows = [
            dict(row)
            for row in (placement.get("predicted_devices") or placement.get("devices") or [])
            if isinstance(row, Mapping)
        ]
        if placement_rows:
            endpoints_by_id = {
                str(row.get("id") or "").strip(): _launch_endpoint(row)
                for row in raw_snapshot
                if str(row.get("id") or "").strip() and _launch_endpoint(row)
            }
            filled_rows: list[dict] = []
            for row in placement_rows:
                if not _launch_endpoint(row):
                    rid = str(row.get("id") or "").strip()
                    if rid in endpoints_by_id:
                        row["endpoint"] = endpoints_by_id[rid]
                if _launch_endpoint(row):
                    filled_rows.append(row)
            if len(filled_rows) == len(placement_rows):
                complete_enumeration = filled_rows
    if not raw_snapshot:
        raise _launch_plan.PlanValidationError(
            "Cannot launch without an ordered RPC device snapshot."
        )
    if complete_enumeration is None:
        complete_enumeration = [dict(row) for row in raw_snapshot]
    _validate_launch_device_ids(raw_snapshot, require_ids=False)
    meta = meta or {}
    plan, _split_text, _persistent_ids, _adapter_rows = _prepare_launch_plan_rows(
        raw_snapshot,
        ctx=ctx,
        model_path=path,
        tensor_split=tensor_split,
        placement=placement,
        schedule_mode=schedule_mode,
        model_id=str(meta.get("id") or ""),
        quant=meta.get("quant"),
        device_enumeration=complete_enumeration,
    )
    debug_args = list(llama_debug_verbose_args())
    runtime_args = list(llama_runtime_args())
    cmd, command_plan = _compile_launch_plan_command(
        plan,
        server_binary=_server_binary(),
        model_path=path,
        ctx=ctx,
        extra_args=[*debug_args, *runtime_args],
    )
    has_tensor_split = bool(str(tensor_split or "").strip())
    if not has_tensor_split:
        _set_argv_flag(cmd, "--tensor-split", None)

    merged_rows = _merge_device_rows_with_placement(raw_snapshot, placement)
    if len(merged_rows) != len(plan.slots):
        raise _launch_plan.PlanValidationError(
            "merged launch rows do not match frozen placement slots"
        )
    resolution = _launch_plan.resolve_plan_rpc_devices(plan)
    snapshot: list[dict] = []
    for index, (row, slot, resolved) in enumerate(
        zip(merged_rows, plan.slots, resolution.devices)
    ):
        runtime_id = str(resolved["runtime_device_id"])
        if runtime_id != command_plan.runtime_device_ids[index]:
            raise _launch_plan.PlanValidationError(
                "compiled runtime device id disagrees with resolved placement mapping"
            )
        persistent = slot.backend_id
        local = dict(row)
        local["endpoint"] = normalize_endpoint(slot.endpoint)
        local["device_key"] = persistent
        local["backend_id"] = persistent
        local["id"] = runtime_id
        local["runtime_device_id"] = runtime_id
        local["placement_index"] = index
        local["layers"] = slot.layers
        local["layer_range"] = list(slot.layer_range)
        local["split"] = slot.split
        snapshot.append(local)

    launch_rpc = ",".join(command_plan.rpc_endpoints) or rpc
    launch_placement = dict(placement) if isinstance(placement, dict) else {}
    launch_placement["predicted_devices"] = [dict(row) for row in snapshot]
    launch_placement["devices"] = [dict(row) for row in snapshot]
    launch_placement["tensor_split"] = command_plan.tensor_split
    launch_placement["rpc_endpoints"] = list(command_plan.rpc_endpoints)
    launch_placement["runtime_device_ids"] = list(command_plan.runtime_device_ids)
    launch_placement["device_keys"] = list(resolution.device_keys)
    launch_placement["placement_indices"] = list(resolution.placement_indices)
    launch_placement["device_enumeration"] = [
        dict(row) for row in resolution.enumeration
    ]
    launch_placement["device_mapping"] = [
        {
            "placement_index": int(resolved["placement_index"]),
            "device_key": str(resolved["device_key"]),
            "runtime_device_id": str(resolved["runtime_device_id"]),
            "endpoint": str(resolved["endpoint"]),
        }
        for resolved in resolution.devices
    ]
    # Final fail-closed admission gate: validate the exact generated command
    # and ordered local device snapshot before any process/diagnostics state is
    # created.  Never run inside _lock.
    try:
        placement_kv = placement.get("kv_mib") if isinstance(placement, dict) else None
        admission_kv = (
            placement_kv
            if (not Path(path).is_file())
            or (isinstance(placement, dict) and placement.get("kv_source") == "explicit")
            else None
        )
        admission = _memory_admission.validate_launch_admission(
            argv=cmd,
            devices=snapshot,
            placement=launch_placement,
            model_path=path,
            ctx=ctx,
            kv_mib=admission_kv,
            approx_params=meta.get("approx_params"),
            phone_hosts=phone_hosts,
            allow_missing_model=not Path(path).is_file(),
            load_mtp=placement.get("load_mtp") if isinstance(placement, dict) else None,
        )
    except _memory_admission.AdmissionError as exc:
        with _lock:
            _error = str(exc)
            _admission_evidence = exc.as_dict()
        raise
    launch_placement["admission"] = admission
    _record_admission_evidence(admission)
    # The caller uses this placement again when health-only evidence is the
    # strongest evidence available. Keep that object aligned with the local
    # launch ids, rather than falling back to the global joint-probe ids.
    if isinstance(placement, dict):
        placement.clear()
        placement.update(launch_placement)
    if _begin_diag_session is not None:
        hint = str(meta.get("id") or meta.get("filename") or path.stem)
        _diag_session = _begin_diag_session(
            MODELS_DIR,
            hint,
            cmd,
            launch_placement,
            snapshot,
            meta=meta,
        )
    else:
        _diag_session = None
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    reader = proc.stdout
    assert reader is not None
    thread = threading.Thread(target=_log_reader, args=(reader,), daemon=True)
    launch_tensor_split = (
        command_plan.tensor_split if has_tensor_split else tensor_split
    )
    fingerprint = reuse_fingerprint(
        path=path,
        ctx=ctx,
        schedule_mode=schedule_mode,
        membership=membership or {
            "profile": CORE_PROFILE_NAME,
            "endpoints": list(command_plan.rpc_endpoints),
            "device_ids": list(command_plan.runtime_device_ids),
            "device_keys": list(command_plan.device_keys),
        },
        tensor_split=launch_tensor_split,
        actual=None,
    )
    with _lock:
        _proc = proc
        _log_thread = thread
        _ready = False
        _error = None
        active_identity = (
            dict(_active_deployment)
            if isinstance(_active_deployment, dict)
            else None
        )
        loaded_identity = {
            "id": meta.get("id"),
            "name": meta.get("name"),
            "filename": meta.get("filename") or path.name,
            "quant": meta.get("quant"),
            "batch": 128,
            "ubatch": 64,
            "n_parallel": 1,
            **fingerprint,
        }
        if active_identity:
            for key in ("deployment_id", "request_id", "attempt"):
                if active_identity.get(key) is not None:
                    loaded_identity[key] = active_identity[key]
            _active_deployment = {
                **active_identity,
                "pid": proc.pid,
                "process_started_at": time.time(),
            }
        _loaded = loaded_identity
        _placement = launch_placement
        _actual_allocation = None
        _tensor_split = launch_tensor_split
        _rpc_used = launch_rpc
        _schedule_mode = schedule_mode
        _launch_membership = dict(membership) if membership else None
        _log_lines.clear()
        _allocation_lines.clear()
    thread.start()
    if _diag_session is not None:
        _diag_session.start_memory_watch(proc.pid)
        try:
            from server_diagnostics import watch_process_exit

            def _rpc_snapshot() -> list[dict] | None:
                if _refresh_rpc_cb is None:
                    return None
                return _refresh_rpc_cb(force=True)

            watch_process_exit(proc, _diag_session, log_tail, _rpc_snapshot, reason="process_exit")
        except ImportError:
            pass


def _qualify_loaded_workers(
    membership: dict | None,
    *,
    placement: dict | None = None,
) -> None:
    """Promote the actually placed launch endpoints after a healthy load.

    A per-peer probe is diagnostic only, and membership alone is not enough
    either: only endpoints present in the launched placement and confirmed by
    runtime placement evidence become active inference members.
    """
    if not membership:
        return
    try:
        import worker_states
    except ImportError:
        return
    endpoints: list[str] = []
    if isinstance(placement, dict):
        for row in (placement.get("predicted_devices") or placement.get("devices") or []):
            if not isinstance(row, dict):
                continue
            endpoint = str(row.get("endpoint") or "").strip()
            if endpoint and endpoint not in endpoints:
                endpoints.append(endpoint)
    if not endpoints:
        for raw in membership.get("endpoints") or []:
            endpoint = str(raw or "").strip()
            if endpoint and endpoint not in endpoints:
                endpoints.append(endpoint)
    for endpoint in endpoints:
        try:
            row = worker_states.get_worker(endpoint)
            name = str((row or {}).get("name") or endpoint)
            if worker_states.is_quarantined(endpoint):
                worker_states.requalify(endpoint, name=name, detail="joint load requalification")
            worker_states.note_individually_verified(
                endpoint, name=name, detail="joint load probe verified"
            )
            worker_states.note_jointly_verified(
                endpoint, name=name, detail="joint coordinator load verified"
            )
            worker_states.mark_inference_qualified(
                endpoint, name=name, detail="healthy coordinator load"
            )
            worker_states.mark_active_worker(
                endpoint, name=name, detail="serving in active RPC set"
            )
        except (ValueError, RuntimeError):
            # Keep load successful even if a diagnostic membership store is
            # unavailable; health and inference remain authoritative.
            continue
    # Workers that were active in an earlier deployment but are not part of
    # the frozen launch membership go back to standby (still individually
    # verified, no longer counted as inference members).
    launched = {normalize_endpoint(ep) for ep in endpoints}
    for existing in worker_states.snapshot():
        ep = str(existing.get("endpoint") or "")
        if not ep:
            continue
        if normalize_endpoint(ep) in launched:
            continue
        if worker_states.is_explicitly_qualified(existing):
            continue
        if existing.get("inference_member") or existing.get("serving"):
            try:
                worker_states.standby(ep, name=existing.get("name"), detail="standby: not in active launch membership")
            except (ValueError, RuntimeError):
                continue


def prepare_launch_plan(
    path: Path,
    meta: dict,
    ctx: int,
    mode: str,
    *,
    rpc_targets: Callable[[], str],
    refresh_rpc: Callable[..., list[dict]],
    phone_hosts: set[str] | None,
    joint_list_devices: Callable[[str], list[dict]] | None = None,
    profile: LaunchProfileAnnotation | dict | None = None,
    coordinator_memory: Mapping[str, Any] | None = None,
    load_mtp: bool = False,
    excluded_endpoints: Iterable[Any] | None = None,
) -> dict[str, Any]:
    """Validate core membership + placement without touching a running server.

    Uses a joint probe on the frozen endpoint list for inference membership.
    ``refresh_rpc`` / per-peer listings remain diagnostic only.  Explicit
    ``excluded_endpoints`` and quarantined ``worker_states`` endpoints are
    removed from the fresh plan before probing/placement.
    """
    profile_obj: LaunchProfileAnnotation | dict | None = profile
    if profile_obj is None and get_core_profile is not None:
        profile_obj = get_core_profile()
    profile_name, endpoints = _profile_name_and_endpoints(profile_obj)
    excluded_norm: set[str] = set()
    for raw_excluded in excluded_endpoints or ():
        normalized = normalize_endpoint(str(raw_excluded or ""))
        if normalized:
            excluded_norm.add(normalized)
    try:
        import worker_states

        for row in worker_states.snapshot():
            if str(row.get("state") or "") != worker_states.QUARANTINED:
                continue
            normalized = normalize_endpoint(str(row.get("endpoint") or ""))
            if normalized:
                excluded_norm.add(normalized)
    except Exception:  # noqa: BLE001 - optional worker state store
        pass
    if excluded_norm and endpoints:
        endpoints = [
            ep
            for ep in endpoints
            if normalize_endpoint(str(ep)) not in excluded_norm
        ]
        if not endpoints:
            raise RuntimeError(
                "Insufficient capacity: no RPC launch endpoints remain after "
                "excluding failed/stalled endpoint(s): "
                + ", ".join(sorted(excluded_norm))
            )

    # Diagnostic refresh is allowed for side caches; it never certifies membership.
    try:
        refreshed_rows = refresh_rpc(force=True)
    except TypeError:
        refreshed_rows = refresh_rpc()
    except Exception:  # noqa: BLE001 — diagnostic only
        refreshed_rows = []
    if profile_name == COLLECTIVE_PROFILE_NAME and not endpoints:
        rpc = str(rpc_targets() or "")
        if not rpc and isinstance(refreshed_rows, list):
            live_eps: list[str] = []
            for row in refreshed_rows:
                if not isinstance(row, Mapping):
                    continue
                ep = normalize_endpoint(str(row.get("endpoint") or ""))
                if ep and ep not in live_eps and ep not in excluded_norm:
                    live_eps.append(ep)
            rpc = ",".join(live_eps)
        if excluded_norm and rpc:
            rpc_parts = [part.strip() for part in rpc.split(",") if part.strip()]
            rpc_kept = [
                part
                for part in rpc_parts
                if normalize_endpoint(part) not in excluded_norm
            ]
            if len(rpc_kept) != len(rpc_parts):
                rpc = ",".join(rpc_kept)
            if not rpc and rpc_parts:
                raise RuntimeError(
                    "Insufficient capacity: no RPC launch targets remain after "
                    "excluding failed/stalled endpoint(s): "
                    + ", ".join(sorted(excluded_norm))
                )
        if not rpc:
            raise RuntimeError(
                "Collective profile has no RPC targets configured or discoverable."
            )
    else:
        rpc = ",".join(endpoints)
        if not rpc:
            raise RuntimeError("Core profile has no launch endpoints configured.")

    if rpc and not mobile_rpc_policy.mobile_rpc_enabled():
        mobile_hosts = {
            str(host).strip().strip("[]").lower()
            for host in (phone_hosts or set())
            if str(host).strip()
        }
        mobile_endpoints = {
            normalize_endpoint(str(row.get("endpoint") or ""))
            for row in (refreshed_rows or [])
            if isinstance(row, Mapping)
            and (
                mobile_rpc_policy.is_mobile_row(row)
                or str(row.get("kind") or "").strip().lower() in {"phone", "unified"}
            )
            and str(row.get("endpoint") or "").strip()
        }
        kept_targets: list[str] = []
        for raw_target in [part.strip() for part in rpc.split(",") if part.strip()]:
            normalized_target = normalize_endpoint(raw_target)
            host = _launch_plan.endpoint_host(normalized_target)
            if host and host in mobile_hosts:
                continue
            if normalized_target and normalized_target in mobile_endpoints:
                continue
            kept_targets.append(raw_target)
        if len(kept_targets) != len([part for part in rpc.split(",") if part.strip()]):
            rpc = ",".join(kept_targets)
            if not rpc:
                disabled_code, disabled_reason = mobile_rpc_policy.mobile_placement_disabled_reason()
                raise RuntimeError(
                    f"{disabled_reason or mobile_rpc_policy.MOBILE_RPC_DISABLED_REASON} "
                    f"({disabled_code or mobile_rpc_policy.MOBILE_RPC_DISABLED_CODE}): no non-mobile "
                    "RPC launch targets remain."
                )

    if joint_list_devices is None:
        raise RuntimeError(
            "Joint --list-devices callback is required for inference membership. "
            "Pass joint_list_devices for the frozen core endpoint list; "
            "per-peer list-devices is diagnostic only."
        )
    try:
        joint_devices = list(joint_list_devices(rpc) or [])
    except Exception as exc:  # noqa: BLE001 — surface as membership failure
        raise RuntimeError(f"Joint --list-devices probe failed: {exc}") from exc
    if not joint_devices:
        raise RuntimeError(
            "Joint --list-devices probe failed for the core endpoint list. "
            "Per-peer list-devices results are diagnostic only."
        )

    membership = freeze_launch_membership(
        joint_devices,
        profile=profile_obj,
        joint_ok=True,
        require_all=True,
        excluded_endpoints=excluded_norm or None,
    )
    devices = list(membership["devices"])
    online_eps = {
        str(d["endpoint"])
        for d in devices
        if d.get("endpoint") and _device_is_online(d, None)
    }
    placement = estimate_placement(
        devices,
        model_file_mib(path),
        ctx,
        meta.get("approx_params"),
        phone_hosts,
        mode=mode,
        online_endpoints=online_eps or None,
        model_path=path,
        coordinator_memory=coordinator_memory,
        load_mtp=load_mtp,
    )
    if not placement.get("ok"):
        raise RuntimeError(placement.get("error") or "Model does not fit the cluster.")
    if (
        isinstance(coordinator_memory, Mapping)
        and coordinator_memory
        and not isinstance(placement.get("coordinator_memory"), Mapping)
    ):
        placement = dict(placement)
        placement["coordinator_memory"] = dict(coordinator_memory)

    # A measured diagnostic split can be supplied for a known heterogeneous
    # canary. Keep it inside the plan so command, evidence and reuse identity
    # agree; never silently rewrite normal/adaptive scheduling.
    override = safe_tensor_split_override()
    predicted_before_override = list(
        placement.get("predicted_devices") or placement.get("devices") or []
    )
    if override and len(predicted_before_override) == len(override.split(",")):
        parts = [int(part) for part in override.split(",")]
        expected_layers = int(placement.get("n_layers") or 0)
        if expected_layers and sum(parts) != expected_layers:
            # A pinned diagnostic split is model-specific; never apply it to
            # a model with a different actual layer count (this caused
            # stories15M to be planned as 41 layers instead of 6).
            override = None
    if override and len(predicted_before_override) == len(override.split(",")):
        parts = [int(part) for part in override.split(",")]
        cursor = 0
        updated_rows: list[dict[str, Any]] = []
        for row, layers in zip(predicted_before_override, parts):
            item = dict(row)
            item["split"] = layers
            item["layers"] = layers
            item["layer_range"] = [cursor, cursor + layers]
            item["safe_tensor_split_override"] = True
            updated_rows.append(item)
            cursor += layers
        placement = dict(placement)
        placement["tensor_split"] = override
        placement["n_layers"] = cursor
        placement["safe_tensor_split_override"] = True
        placement["predicted_devices"] = updated_rows
        placement["devices"] = list(updated_rows)

    # Placement row order is authoritative and already canonical from the
    # scheduler. Never reorder rows against tensor_split/layer ranges here:
    # launch endpoints, --device mapping, snapshots and tensor-split all follow
    # this exact order.
    placement = dict(placement)
    selected_before_resolution = [
        dict(row)
        for row in (
            placement.get("predicted_devices") or placement.get("devices") or []
        )
        if isinstance(row, Mapping)
    ]
    if selected_before_resolution:
        normalized_selected: list[dict[str, Any]] = []
        selected_endpoints: list[str] = []
        for row in selected_before_resolution:
            item = dict(row)
            endpoint = _launch_endpoint(item)
            key = _persistent_device_id(item, endpoint)
            item["endpoint"] = endpoint
            item["device_key"] = key
            item["backend_id"] = key
            normalized_selected.append(item)
            if endpoint and endpoint not in selected_endpoints:
                selected_endpoints.append(endpoint)
        enumeration_rows = [
            dict(row) for row in membership.get("devices") or []
        ]
        resolution = _launch_plan.resolve_rpc_device_ids(
            normalized_selected,
            enumeration_rows,
            selected_endpoints,
        )
        resolved_predicted = [dict(row) for row in resolution.devices]
        placement["predicted_devices"] = resolved_predicted
        placement["devices"] = [dict(row) for row in resolved_predicted]
        placement["rpc_endpoints"] = list(resolution.included_endpoints)
        placement["runtime_device_ids"] = list(resolution.runtime_device_ids)
        placement["device_keys"] = list(resolution.device_keys)
        placement["placement_indices"] = list(resolution.placement_indices)
        placement["device_enumeration"] = [
            dict(row) for row in resolution.enumeration
        ]
        placement["device_mapping"] = [
            {
                "placement_index": int(row["placement_index"]),
                "device_key": str(row["device_key"]),
                "runtime_device_id": str(row["runtime_device_id"]),
                "endpoint": str(row["endpoint"]),
            }
            for row in resolution.devices
        ]
    else:
        placement["device_enumeration"] = [
            dict(row) for row in membership.get("devices") or []
        ]
    if membership.get("device_keys"):
        placement["membership_device_keys"] = list(membership["device_keys"])
    tensor_split = placement.get("tensor_split") or None
    candidate = reuse_fingerprint(
        path=path,
        ctx=ctx,
        schedule_mode=mode,
        membership=membership,
        tensor_split=tensor_split,
        actual=None,
    )
    plan_result: dict[str, Any] = {
        "profile": profile_name,
        "membership": membership,
        "placement": placement,
        "tensor_split": tensor_split,
        "rpc": membership["rpc"],
        "devices": devices,
        "candidate": candidate,
        "meta": meta,
        "path": path,
        "mode": mode,
        "ctx": ctx,
    }
    # Mandatory GGUF-aware admission before this candidate can displace a
    # healthy server.  Missing placeholder paths are tolerated only so legacy
    # structural tests keep working; real resolved model files always fail
    # closed on malformed/capacity-invalid metadata.
    try:
        admission = _validate_plan_admission(
            plan_result,
            path=path,
            ctx=ctx,
            meta=meta,
            phone_hosts=phone_hosts,
            allow_missing_model=not Path(path).is_file(),
        )
    except _memory_admission.AdmissionError as exc:
        _record_admission_evidence(exc.as_dict())
        raise
    plan_result["admission"] = admission
    if isinstance(placement, dict):
        placement = dict(placement)
        placement["admission"] = admission
        plan_result["placement"] = placement
    _record_admission_evidence(admission)
    return plan_result


def _identified_load_failure(
    observation: LoadFailureObservation | None,
    last_known_good: LastKnownGoodSnapshot,
) -> str | None:
    if not isinstance(observation, LoadFailureObservation):
        return None
    profile_name, profile_endpoints = _profile_name_and_endpoints(
        last_known_good.profile
    )
    expected = tuple(normalize_endpoint(endpoint) for endpoint in profile_endpoints)
    observed_endpoints = tuple(
        normalize_endpoint(endpoint) for endpoint in observation.core_endpoints
    )
    observed_statuses = tuple(
        (normalize_endpoint(endpoint), status)
        for endpoint, status in observation.endpoint_reachability
    )
    if (
        observation.source != LOAD_FAILURE_OBSERVATION_SOURCE
        or profile_name not in {
            CORE_PROFILE_NAME,
            SERVER_ONLY_PROFILE_NAME,
            COLLECTIVE_PROFILE_NAME,
        }
        or str(last_known_good.profile.get("profile") or "") not in {
            CORE_PROFILE_NAME,
            SERVER_ONLY_PROFILE_NAME,
            COLLECTIVE_PROFILE_NAME,
        }
        or not expected
        or len(expected) != len(set(expected))
        or observed_endpoints != expected
        or tuple(endpoint for endpoint, _ in observed_statuses) != expected
    ):
        return None
    failed = [
        endpoint
        for endpoint, reachable in observed_statuses
        if reachable is False
    ]
    if len(failed) != 1 or any(
        reachable is not True
        for endpoint, reachable in observed_statuses
        if endpoint != failed[0]
    ):
        return None
    return failed[0]


def _attempt_load_time_recovery(
    *,
    load_error: str,
    observer: Callable[[list[str]], LoadFailureObservation | None] | None,
    last_known_good: LastKnownGoodSnapshot | None,
) -> LoadRecoveryError | None:
    if observer is None or last_known_good is None:
        return None
    _, endpoints = _profile_name_and_endpoints(last_known_good.profile)
    try:
        observation = observer(list(endpoints))
    except Exception:
        return None
    failed_endpoint = _identified_load_failure(observation, last_known_good)
    if failed_endpoint is None:
        return None
    try:
        import recovery

        result = recover_worker_loss(
            failed_endpoint=failed_endpoint,
            loss_phase=recovery.LOSS_LOAD_TIME,
            last_known_good=last_known_good,
        )
    except Exception as exc:  # noqa: BLE001 - preserve candidate load failure
        error = f"recovery invocation failed: {exc}"
        with _deployment_lock:
            _deployment["state"] = "FAILED"
            _deployment["circuit_open"] = True
            _deployment["last_error"] = error
            _deployment["last_failure_at"] = time.time()
        result = {
            "ok": False,
            "accepting_requests": False,
            "reason": error,
        }
    if isinstance(result, dict):
        result.setdefault("original_error", load_error)
    return LoadRecoveryError(load_error, result)


def _mark_mobile_placement_failed(
    placement: Any,
    *,
    reason: str,
    code: str = "mobile_worker_failed",
    phase: str = "load",
    quarantine: bool = True,
) -> list[dict[str, Any]]:
    """Record mobile failures, quarantine, and clear active placement state."""
    global _actual_allocation
    failed: list[dict[str, Any]] = []
    for item in mobile_runtime.placement_mobile_endpoints(placement):
        endpoint = item["endpoint"]
        entry = mobile_runtime.mark_failed(
            endpoint,
            reason=str(reason),
            code=str(code),
            phase=str(phase),
            device_id=item.get("device_id"),
            temporarily=True,
            quarantine=bool(quarantine),
        )
        failed.append(entry)
        try:
            import worker_states

            name = item.get("device_id") or endpoint
            worker_states.quarantine(endpoint, reason=str(reason), name=name)
        except Exception:  # noqa: BLE001 - monitor state is still authoritative
            pass
    if failed:
        with _lock:
            _actual_allocation = None
    return failed


def _admit_mobile_preflight(
    placement: Any,
    *,
    membership: Mapping[str, Any] | None,
    canary_runner: Callable[..., Mapping[str, Any]] | None = None,
    path: Path | str | None = None,
    ctx: int | None = None,
) -> dict[str, Any]:
    del path, ctx
    live_devices = None
    if isinstance(membership, Mapping):
        devices = membership.get("devices")
        if isinstance(devices, (list, tuple)):
            live_devices = [dict(row) for row in devices if isinstance(row, Mapping)]
    return mobile_canary.preflight_mobile_placement(
        placement,
        live_devices=live_devices,
        canary_runner=canary_runner,
    )


def load_progress_snapshot(now: float | None = None) -> dict[str, Any]:
    """Return the current/final JSON-safe load progress snapshot (no sampling)."""
    monitor = _load_progress_monitor
    if monitor is not None:
        try:
            snapshot = monitor.diagnostic_snapshot(now=now)
            if isinstance(snapshot, Mapping):
                return dict(snapshot)
        except Exception:  # noqa: BLE001 - state reads must never fail
            pass
    return _load_progress.empty_load_progress_snapshot(now)


def _plan_endpoints(plan: Mapping[str, Any] | None) -> list[str]:
    if not isinstance(plan, Mapping):
        return []
    placement = plan.get("placement") if isinstance(plan.get("placement"), Mapping) else {}
    rows = list(
        placement.get("predicted_devices")
        or placement.get("devices")
        or plan.get("devices")
        or []
    )
    endpoints: list[str] = []
    for row in rows:
        if isinstance(row, Mapping) and row.get("endpoint"):
            endpoint = normalize_endpoint(str(row.get("endpoint")))
            if endpoint and endpoint not in endpoints:
                endpoints.append(endpoint)
    if not endpoints:
        for raw in placement.get("rpc_endpoints") or []:
            endpoint = normalize_endpoint(str(raw or ""))
            if endpoint and endpoint not in endpoints:
                endpoints.append(endpoint)
    if not endpoints:
        membership = plan.get("membership") if isinstance(plan.get("membership"), Mapping) else {}
        for raw in membership.get("endpoints") or []:
            endpoint = normalize_endpoint(str(raw or ""))
            if endpoint and endpoint not in endpoints:
                endpoints.append(endpoint)
    if not endpoints:
        rpc_text = str(plan.get("rpc") or (plan.get("membership") or {}).get("rpc") or "")
        for part in rpc_text.split(","):
            endpoint = normalize_endpoint(part.strip())
            if endpoint and endpoint not in endpoints:
                endpoints.append(endpoint)
    return endpoints


def _plan_device_rows(plan: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(plan, Mapping):
        return []
    placement = plan.get("placement") if isinstance(plan.get("placement"), Mapping) else {}
    rows = (
        placement.get("predicted_devices")
        or placement.get("devices")
        or plan.get("devices")
        or []
    )
    return [dict(row) for row in rows if isinstance(row, Mapping)]


def _placement_summary(
    placement: Mapping[str, Any] | None,
    *,
    plan: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    if not isinstance(placement, Mapping):
        return None
    rows = list(
        placement.get("predicted_devices")
        or placement.get("devices")
        or []
    )
    devices: list[dict[str, Any]] = []
    endpoints: list[str] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        endpoint = normalize_endpoint(str(row.get("endpoint") or "")) if row.get("endpoint") else None
        if endpoint and endpoint not in endpoints:
            endpoints.append(endpoint)
        devices.append(
            {
                "id": row.get("id"),
                "runtime_device_id": row.get("runtime_device_id") or row.get("id"),
                "device_key": row.get("device_key") or row.get("backend_id"),
                "endpoint": endpoint,
                "kind": row.get("kind"),
                "layers": row.get("layers"),
                "layer_range": list(row.get("layer_range") or [])
                if isinstance(row.get("layer_range"), (list, tuple))
                else row.get("layer_range"),
                "split": row.get("split"),
                "placement_index": row.get("placement_index"),
                "mobile": bool(row.get("mobile") or row.get("phone")),
            }
        )
    if not endpoints:
        for raw in placement.get("rpc_endpoints") or []:
            endpoint = normalize_endpoint(str(raw or ""))
            if endpoint and endpoint not in endpoints:
                endpoints.append(endpoint)
    membership = (
        plan.get("membership")
        if isinstance(plan, Mapping) and isinstance(plan.get("membership"), Mapping)
        else {}
    )
    profile = (
        plan.get("profile") if isinstance(plan, Mapping) else None
    ) or membership.get("profile") or placement.get("profile")
    return load_stall._json_safe(
        {
            "profile": profile,
            "mode": placement.get("mode")
            or (plan.get("mode") if isinstance(plan, Mapping) else None),
            "tensor_split": placement.get("tensor_split")
            or (plan.get("tensor_split") if isinstance(plan, Mapping) else None),
            "n_layers": placement.get("n_layers"),
            "endpoints": endpoints,
            "rpc_endpoints": list(placement.get("rpc_endpoints") or endpoints),
            "devices": devices,
            "estimated_time_ms": placement.get("estimated_time_ms"),
            "weight_mib": placement.get("weight_mib"),
            "source": placement.get("mode") or placement.get("source"),
        }
    )


def _last_progress_summary_from_snapshot(
    snapshot: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if not isinstance(snapshot, Mapping):
        return None
    value = snapshot.get("last_progress")
    if isinstance(value, Mapping):
        return load_stall._json_safe(dict(value))
    if snapshot.get("last_progress_at") is not None:
        return load_stall._json_safe(
            {
                "at": snapshot.get("last_progress_at"),
                "age_s": snapshot.get("last_progress_age_s"),
                "phase": snapshot.get("last_progress_phase")
                or snapshot.get("phase")
                or snapshot.get("stage"),
                "source": snapshot.get("progress_source"),
                "log_phase": snapshot.get("log_phase"),
            }
        )
    return None


def _fallback_failure_category(message: Any) -> str:
    lower = str(message or "").lower()
    if any(
        token in lower
        for token in (
            "timed out",
            "timeout",
            "time limit",
            "deadline exceeded",
            "no progress",
            "stalled",
        )
    ):
        return "timeout"
    if any(
        token in lower
        for token in (
            "memory",
            "admission",
            "allocat",
            "capacity",
            "deficit",
            "does not fit",
            "out of memory",
        )
    ):
        return "resources"
    if "allocation plan" in lower or any(
        token in lower for token in ("placement", "split", "plan")
    ):
        return "allocation_plan"
    if any(token in lower for token in ("worker", "handshake", "rpc", "connect")):
        return "worker_connection"
    return "load_failed"


def _final_failure_classification(
    category: str,
    reason: str,
    *,
    at: float | None = None,
    base: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    timestamp = float(at if at is not None else time.time())
    resolved = str(category or "load_failed")
    base_map = base if isinstance(base, Mapping) else {}
    evidence = (
        dict(base_map.get("evidence"))
        if isinstance(base_map.get("evidence"), Mapping)
        else {}
    )
    evidence.setdefault("final_failure", True)
    return load_stall._json_safe(
        {
            "category": resolved,
            "label": load_stall.CATEGORY_LABELS.get(resolved, resolved),
            "reason": str(reason or resolved),
            "stalled_endpoint": None,
            "evidence": evidence,
            "at": timestamp,
        }
    )


def _quarantine_stalled_endpoint(
    endpoint: Any,
    *,
    category: str,
    reason: str,
    phase: str,
    placement: Mapping[str, Any] | None = None,
    device_rows: Iterable[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Quarantine only the failed RPC endpoint and report prior state evidence."""
    normalized = normalize_endpoint(str(endpoint or ""))
    result: dict[str, Any] = {
        "endpoint": normalized or str(endpoint or ""),
        "mobile": False,
        "code": str(category or "stalled_rpc_endpoint"),
        "reason": str(reason),
        "phase": str(phase or "load"),
        "already_quarantined": False,
        "worker_state": None,
        "monitor_state": None,
    }
    if not normalized:
        result["error"] = "invalid endpoint"
        return load_stall._json_safe(result)
    try:
        mobile_items = (
            mobile_runtime.placement_mobile_endpoints(placement)
            if isinstance(placement, Mapping)
            else []
        )
    except Exception:  # noqa: BLE001
        mobile_items = []
    mobile_item: dict[str, Any] | None = None
    for item in mobile_items:
        if normalize_endpoint(str(item.get("endpoint") or "")) == normalized:
            mobile_item = dict(item)
            break
    if mobile_item is None:
        for row in device_rows or ():
            if not isinstance(row, Mapping):
                continue
            if normalize_endpoint(str(row.get("endpoint") or "")) != normalized:
                continue
            kind = str(row.get("kind") or "").strip().lower()
            if row.get("mobile") or row.get("phone") or kind in {"phone", "unified"}:
                mobile_item = {
                    "endpoint": normalized,
                    "device_id": row.get("device_id")
                    or row.get("device_key")
                    or row.get("id")
                    or normalized,
                }
                break
    is_mobile = mobile_item is not None
    result["mobile"] = is_mobile
    try:
        import worker_states

        existing = worker_states.get_worker(normalized)
        name = (
            (existing or {}).get("name")
            or (mobile_item or {}).get("device_id")
            or normalized
        )
        already = bool(worker_states.is_quarantined(normalized))
        result["already_quarantined"] = already
        result["prior_worker_state"] = (existing or {}).get("state")
        if not already:
            try:
                updated = worker_states.quarantine(
                    normalized,
                    reason=str(reason),
                    name=name,
                    code=str(category or "stalled_rpc_endpoint"),
                    phase=str(phase or "load"),
                )
            except TypeError:
                updated = worker_states.quarantine(
                    normalized, reason=str(reason), name=name
                )
        else:
            updated = existing or worker_states.get_worker(normalized)
        result["worker_state"] = (updated or {}).get("state")
        result["quarantine_reason"] = (updated or {}).get("quarantine_reason")
        result["worker_code"] = (updated or {}).get("quarantine_code")
        result["worker_phase"] = (updated or {}).get("quarantine_phase")
    except Exception as exc:  # noqa: BLE001 - monitor state may still update
        result["worker_error"] = f"{type(exc).__name__}: {exc}"[:200]
    if is_mobile:
        try:
            existing_monitor = mobile_runtime.monitor_exclusion_info(normalized)
            if existing_monitor is not None:
                if existing_monitor.get("quarantined"):
                    result["already_quarantined"] = True
                result["monitor_state"] = existing_monitor.get("state")
                result["monitor_code"] = existing_monitor.get("code")
                result["monitor_reason"] = existing_monitor.get("reason")
            elif result.get("prior_worker_state") == worker_states.QUARANTINED:
                # Already quarantined by the shared worker-state mechanism.
                result["already_quarantined"] = True
            else:
                entry = mobile_runtime.mark_failed(
                    normalized,
                    reason=str(reason),
                    code=str(category or "stalled_rpc_endpoint"),
                    phase=str(phase or "load"),
                    device_id=(mobile_item or {}).get("device_id"),
                    temporarily=True,
                    quarantine=True,
                )
                if isinstance(entry, Mapping):
                    result["monitor_state"] = entry.get("state")
                    result["monitor_code"] = entry.get("code")
                    result["monitor_reason"] = entry.get("reason")
        except Exception as exc:  # noqa: BLE001
            result["monitor_error"] = f"{type(exc).__name__}: {exc}"[:200]
    return load_stall._json_safe(result)


def load_model(
    spec: str,
    ctx: int,
    *,
    rpc_targets: Callable[[], str],
    refresh_rpc: Callable[..., list[dict]],
    phone_hosts: set[str] | None,
    wait_timeout: float = 600,
    schedule_mode: str | None = None,
    max_retries: int | None = None,
    joint_list_devices: Callable[[str], list[dict]] | None = None,
    profile: LaunchProfileAnnotation | dict | None = None,
    load_failure_observer: (
        Callable[[list[str]], LoadFailureObservation | None] | None
    ) = None,
    stage_observer: Callable[[str, str | None], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    canary_runner: Callable[..., Mapping[str, Any]] | None = None,
    mobile_canary_runner: Callable[..., Mapping[str, Any]] | None = None,
    deployment_id: str | None = None,
    coordinator_memory: Mapping[str, Any] | None = None,
    load_mtp: bool = False,
    _allow_recovery: bool = True,
    inactivity_timeout_s: float | None = None,
    stall_replan_retries: int | None = None,
    stall_recovery_enabled: bool | None = None,
    progress_clock: Callable[[], float] | None = None,
    progress_process_sampler: Callable[..., Any] | None = None,
    progress_socket_sampler: Callable[..., Any] | None = None,
    progress_sleep: Callable[[float], None] | None = None,
    progress_sample_interval_s: float | None = None,
    progress_poll_interval_s: float | None = None,
    progress_coordinator_provider: Callable[[], Any] | None = None,
    progress_worker_telemetry_provider: Callable[..., Any] | None = None,
    progress_dashboard_provider: Callable[[], Any] | None = None,
    progress_threshold_mib: float | None = None,
) -> str:
    """Load a GGUF on llama-server with Adaptive Layer Scheduler placement.

    Default launch membership is the named **core** profile (PC + cluster-server).
    Candidate validation (joint probe, ids, placement) runs before unloading a
    working server. Distributed RPC is mandatory when >=2 online workers exist.
    """
    if ctx < 64 or ctx > 131072:
        raise ValueError("Context must be between 64 and 131072.")
    path, meta = resolve_model_path(spec)
    mode = resolve_schedule_mode(schedule_mode or os.environ.get("SCHEDULE_MODE"))
    retries = LOAD_RETRIES if max_retries is None else max(0, int(max_retries))
    last_known_good = _capture_last_known_good()
    global _refresh_rpc_cb, _joint_list_devices_cb, _error, _actual_allocation
    global _canary_evidence, _load_diagnostics, _active_deployment
    global _load_progress_monitor, _active_load_wait_monitor
    _refresh_rpc_cb = refresh_rpc
    _joint_list_devices_cb = joint_list_devices

    resolved_deployment_id = str(
        deployment_id or f"load-{int(time.time() * 1000):x}-{time.time_ns() & 0xffffff:06x}"
    )
    model_name = str(meta.get("name") or path.name)
    load_started_at = time.time()
    current_stage = _load_lifecycle.STAGE_VALIDATING_MODEL
    if inactivity_timeout_s is None:
        if LOAD_INACTIVITY_TIMEOUT_S != _INITIAL_LOAD_INACTIVITY_TIMEOUT_S:
            raw_inactivity_timeout = LOAD_INACTIVITY_TIMEOUT_S
        else:
            raw_inactivity_timeout = load_stall.load_inactivity_timeout_s()
    else:
        raw_inactivity_timeout = inactivity_timeout_s
    try:
        resolved_inactivity_timeout = float(raw_inactivity_timeout)
    except (TypeError, ValueError):
        resolved_inactivity_timeout = load_stall.DEFAULT_LOAD_INACTIVITY_TIMEOUT_S
    if not math.isfinite(resolved_inactivity_timeout) or resolved_inactivity_timeout <= 0:
        resolved_inactivity_timeout = load_stall.DEFAULT_LOAD_INACTIVITY_TIMEOUT_S
    if stall_replan_retries is None:
        if STALL_REPLAN_RETRIES != _INITIAL_STALL_REPLAN_RETRIES:
            raw_stall_retries = STALL_REPLAN_RETRIES
        else:
            raw_stall_retries = load_stall.stall_replan_retries()
    else:
        raw_stall_retries = stall_replan_retries
    try:
        resolved_stall_replan_retries = max(0, int(raw_stall_retries))
    except (TypeError, ValueError):
        resolved_stall_replan_retries = load_stall.DEFAULT_STALL_REPLAN_RETRIES
    if stall_recovery_enabled is None:
        if STALL_RECOVERY_ENABLED != _INITIAL_STALL_RECOVERY_ENABLED:
            resolved_stall_recovery_enabled = bool(STALL_RECOVERY_ENABLED)
        else:
            resolved_stall_recovery_enabled = load_stall.stall_recovery_enabled()
    else:
        resolved_stall_recovery_enabled = bool(stall_recovery_enabled)
    if progress_threshold_mib is None:
        try:
            progress_threshold_mib = float(
                mobile_policy.policy_settings().get("mobile_runtime_pressure_mib")
            )
            if not math.isfinite(progress_threshold_mib) or progress_threshold_mib <= 0:
                progress_threshold_mib = None
        except Exception:  # noqa: BLE001 - optional telemetry threshold
            progress_threshold_mib = None
    progress_config = {
        "inactivity_timeout_s": resolved_inactivity_timeout,
        "stall_replan_retries": resolved_stall_replan_retries,
        "stall_recovery_enabled": resolved_stall_recovery_enabled,
    }
    progress_monitor = _load_progress.LoadProgressMonitor(
        clock=progress_clock or time.time,
        process_sampler=progress_process_sampler,
        socket_sampler=progress_socket_sampler,
        wait_clock=progress_clock or time.monotonic,
        sleep=progress_sleep or time.sleep,
        config=progress_config,
        dashboard_provider=progress_dashboard_provider,
    )
    progress_monitor.configure_wait(
        coordinator_provider=progress_coordinator_provider or _coordinator_observation,
        worker_telemetry_provider=progress_worker_telemetry_provider,
        poll_interval_s=progress_poll_interval_s,
        sample_interval_s=progress_sample_interval_s,
        config=progress_config,
    )
    progress_monitor.begin_load(
        deployment_id=resolved_deployment_id,
        request_id=resolved_deployment_id,
        model=model_name,
        model_path=str(path),
        started_at=progress_monitor._now(),
        stage=current_stage,
        config=progress_config,
    )
    attempts: list[dict[str, Any]] = []
    load_diag: dict[str, Any] = {
        "deployment_id": resolved_deployment_id,
        "request_id": resolved_deployment_id,
        "model_id": meta.get("id"),
        "model": model_name,
        "model_path": str(path),
        "ctx": ctx,
        "schedule_mode": mode,
        "max_retries": retries,
        "started_at": load_started_at,
        "attempts": attempts,
        "status": "running",
        "final_error": None,
        "recovery": None,
        "stall_diagnostics": None,
        "failed_endpoint": None,
        "failure_category": None,
        "failed_phase": None,
        "last_progress": None,
        "retry_result": None,
        "final_placement": None,
        "final_failure_category": None,
        "excluded_endpoints": [],
        "classification": None,
        "stall_recovery": {
            "enabled": resolved_stall_recovery_enabled,
            "inactivity_timeout_s": resolved_inactivity_timeout,
            "stall_replan_retries": resolved_stall_replan_retries,
        },
    }
    stall_state: dict[str, Any] = {
        "replans_used": 0,
        "excluded_endpoints": [],
        "pending_retry_context": None,
        "current_retry_context": None,
        "stall_diagnostics": None,
        "failed_endpoint": None,
        "failure_category": None,
        "failed_phase": None,
        "last_progress": None,
        "retry_result": None,
        "final_placement": None,
        "failure_message": None,
    }

    def _remember_active_deployment(*, attempt: int, stage: str) -> None:
        global _active_deployment
        with _lock:
            proc_now = _proc
            proc_alive = proc_now is not None and proc_now.poll() is None
            existing_map = (
                dict(_active_deployment)
                if isinstance(_active_deployment, dict)
                else {}
            )
            if (
                attempt == 0
                and proc_alive
                and existing_map.get("deployment_id") != resolved_deployment_id
            ):
                # Candidate validation happens before an existing healthy
                # deployment is displaced; keep its process identity active.
                return
            existing = (
                existing_map
                if existing_map.get("deployment_id") == resolved_deployment_id
                else {}
            )
            _active_deployment = {
                **existing,
                "deployment_id": resolved_deployment_id,
                "request_id": resolved_deployment_id,
                "model_id": meta.get("id"),
                "model": model_name,
                "model_path": str(path),
                "ctx": ctx,
                "schedule_mode": mode,
                "attempt": attempt,
                "stage": stage,
                "started_at": load_started_at,
            }

    def _sync_diagnostics(**fields: Any) -> None:
        global _load_diagnostics
        with _lock:
            load_diag.update(fields)
            load_diag["attempts"] = attempts
            _load_diagnostics = load_diag

    _remember_active_deployment(attempt=0, stage=current_stage)
    with _lock:
        _canary_evidence = None
        _load_diagnostics = load_diag
        _load_progress_monitor = progress_monitor
        _active_load_wait_monitor = None

    def _emit_stage(stage: str, message: str | None = None) -> None:
        nonlocal current_stage
        current_stage = stage
        try:
            progress_monitor.set_stage(stage, message)
        except Exception:  # noqa: BLE001 - telemetry must never break a load
            pass
        if stage_observer is None:
            return
        try:
            stage_observer(stage, message)
        except Exception:  # noqa: BLE001 - observers must never break a load
            pass

    def _is_cancelled() -> bool:
        return bool(cancel_check is not None and cancel_check())

    def _raise_if_cancelled() -> None:
        if _is_cancelled():
            try:
                progress_monitor.finish_cancelled(reason="Load cancelled by operator.")
            except Exception:  # noqa: BLE001
                pass
            raise LoadCancelled("Load cancelled by operator.")

    def _new_attempt(stage: str) -> dict[str, Any]:
        record: dict[str, Any] = {
            "attempt": len(attempts) + 1,
            "deployment_id": resolved_deployment_id,
            "model_id": meta.get("id"),
            "model": model_name,
            "model_path": str(path),
            "ctx": ctx,
            "stage": stage,
            "started_at": time.time(),
            "status": "running",
            "reason": None,
            "error": None,
            "timed_out": False,
            "exit_code": None,
            "cleanup": None,
            "failure_category": None,
            "failed_phase": None,
            "stall_diagnostics": None,
            "excluded_endpoint": None,
            "retry": None,
            "final_placement": None,
        }
        attempts.append(record)
        try:
            progress_monitor.begin_attempt(
                attempt=record["attempt"],
                started_at=progress_monitor._now(),
                deployment_id=resolved_deployment_id,
                request_id=resolved_deployment_id,
                model=model_name,
                model_path=str(path),
                stage=stage,
            )
        except Exception:  # noqa: BLE001
            pass
        _sync_diagnostics(status="running", attempts=attempts)
        return record

    def _safe_cleanup() -> dict[str, Any] | None:
        try:
            cleanup = _cleanup_incomplete_process()
        except Exception as exc:  # noqa: BLE001 - cleanup diagnostics must not mask failure
            return {
                "pid": None,
                "reason": f"cleanup_exception: {exc}",
                "exit_code": None,
                "was_ready": False,
            }
        return cleanup if isinstance(cleanup, dict) else None

    def _finish_attempt(
        record: dict[str, Any],
        *,
        reason: str,
        error: str | None,
        cleanup: dict[str, Any] | None = None,
        exit_code: int | None = None,
        timed_out: bool = False,
        timeout_s: float | None = None,
        canary: Mapping[str, Any] | None = None,
        cancelled: bool = False,
        process: Mapping[str, Any] | None = None,
        failure_category: str | None = None,
        failed_phase: str | None = None,
        stall_diagnostics: Mapping[str, Any] | None = None,
        excluded_endpoint: str | None = None,
        retry: Mapping[str, Any] | None = None,
        final_placement: Mapping[str, Any] | None = None,
    ) -> None:
        record["finished_at"] = time.time()
        try:
            record["duration_s"] = round(
                max(0.0, float(record["finished_at"]) - float(record.get("started_at") or record["finished_at"])),
                3,
            )
        except (TypeError, ValueError):
            record["duration_s"] = None
        record["reason"] = reason
        record["error"] = str(error) if error is not None else None
        record["timed_out"] = bool(timed_out)
        if timeout_s is not None:
            record["timeout_s"] = float(timeout_s)
        record["cancelled"] = bool(cancelled)
        record["status"] = "cancelled" if cancelled else "failed"
        record["stage"] = record.get("stage") or current_stage
        cleanup_map = cleanup if isinstance(cleanup, Mapping) else None
        if cleanup_map is not None:
            record["cleanup"] = dict(cleanup_map)
            record["cleanup_reason"] = cleanup_map.get("reason")
            if exit_code is None:
                raw_code = cleanup_map.get("exit_code")
                if isinstance(raw_code, int) and not isinstance(raw_code, bool):
                    exit_code = raw_code
        if exit_code is not None:
            record["exit_code"] = int(exit_code)
        if process is not None:
            record["process"] = dict(process)
            if record.get("pid") is None and process.get("pid") is not None:
                record["pid"] = process.get("pid")
            if exit_code is None and process.get("exit_code") is not None:
                exit_code = process.get("exit_code")
                if isinstance(exit_code, int) and not isinstance(exit_code, bool):
                    record["exit_code"] = int(exit_code)
        if canary is not None:
            record["canary"] = deepcopy(dict(canary))
        if failure_category is not None:
            record["failure_category"] = str(failure_category)
        if failed_phase is not None:
            record["failed_phase"] = str(failed_phase)
        if stall_diagnostics is not None:
            record["stall_diagnostics"] = load_stall._json_safe(
                deepcopy(dict(stall_diagnostics))
            )
        if excluded_endpoint is not None:
            record["excluded_endpoint"] = str(excluded_endpoint)
        if retry is not None:
            record["retry"] = load_stall._json_safe(deepcopy(dict(retry)))
        if final_placement is not None:
            record["final_placement"] = load_stall._json_safe(
                deepcopy(dict(final_placement))
            )
        _sync_diagnostics(
            status="cancelled" if cancelled else "failed",
            final_error=str(error) if error is not None else None,
            attempts=attempts,
        )

    def _finalize_early_monitor_failure(
        category: str,
        message: str,
        *,
        failed_endpoint: str | None = None,
    ) -> None:
        try:
            snapshot = progress_monitor.diagnostic_snapshot()
            base = (
                snapshot.get("classification")
                if isinstance(snapshot, Mapping)
                else None
            )
            classification = _final_failure_classification(
                category,
                message,
                base=base if isinstance(base, Mapping) else None,
            )
            progress_monitor.finish_failure(
                classification=classification,
                failure_reason=message,
                failed_endpoint=failed_endpoint,
                failed_phase=current_stage,
                last_progress=_last_progress_summary_from_snapshot(snapshot),
            )
        except Exception:  # noqa: BLE001
            pass

    def _record_failed_admission(exc: _memory_admission.AdmissionError) -> None:
        global _error
        with _lock:
            _error = str(exc)
        _record_admission_evidence(exc.as_dict())
        with _deployment_lock:
            _deployment["last_error"] = str(exc)
            _deployment["last_failure_at"] = time.time()

    def _admit_plan(candidate_plan: dict[str, Any]) -> None:
        candidate_path = Path(candidate_plan.get("path") or path)
        if not (
            candidate_path.is_file()
            or _plan_has_explicit_model_sizes(candidate_plan)
        ):
            return
        try:
            admission = _validate_plan_admission(
                candidate_plan,
                path=candidate_path,
                ctx=ctx,
                meta=candidate_plan.get("meta") or meta,
                phone_hosts=phone_hosts,
                allow_missing_model=True,
            )
        except _memory_admission.AdmissionError as exc:
            _record_failed_admission(exc)
            raise
        candidate_plan["admission"] = admission
        candidate_placement = candidate_plan.get("placement")
        if isinstance(candidate_placement, dict):
            candidate_placement["admission"] = admission
        _record_admission_evidence(admission)

    def _try_generic_restore(
        snapshot: LastKnownGoodSnapshot | None,
        *,
        original_error: str | None = None,
    ) -> dict[str, Any] | None:
        """Reload a previously displaced known-good model after failure.

        This runs only when the caller loaded a replacement over a validated
        existing deployment (``snapshot``) and normal recovery did not handle
        the failure.  The original candidate failure is never hidden: callers
        raise :class:`LoadRecoveryError` containing both errors.  Placement is
        only reported from the restored deployment's own runtime evidence.
        """
        global _load_diagnostics, _load_progress_monitor, _active_load_wait_monitor
        nonlocal current_stage
        if not _allow_recovery or snapshot is None:
            return None
        outer_progress_monitor = _load_progress_monitor
        restore_id = f"{resolved_deployment_id}-restore"
        restore_profile: Any = snapshot.profile
        if LaunchProfile is not None and isinstance(snapshot.profile, dict):
            profile_name, profile_endpoints = _profile_name_and_endpoints(
                snapshot.profile
            )
            try:
                restore_profile = LaunchProfile(
                    name=profile_name,
                    endpoints=tuple(profile_endpoints),
                    members=tuple(snapshot.profile.get("members") or ()),
                )
            except TypeError:
                restore_profile = snapshot.profile
        try:
            message = load_model(
                snapshot.path,
                snapshot.ctx,
                rpc_targets=rpc_targets,
                refresh_rpc=refresh_rpc,
                phone_hosts=phone_hosts,
                wait_timeout=wait_timeout,
                schedule_mode=str(snapshot.loaded.get("schedule_mode") or mode),
                max_retries=0,
                joint_list_devices=joint_list_devices,
                profile=restore_profile,
                load_failure_observer=None,
                stage_observer=None,
                cancel_check=None,
                canary_runner=canary_runner,
                mobile_canary_runner=mobile_canary_runner,
                deployment_id=restore_id,
                coordinator_memory=coordinator_memory,
                load_mtp=load_mtp,
                _allow_recovery=False,
            )
            restored_status = status_dict()
            verification = restored_status.get("placement_verification")
            match = restored_status.get("placement_match")
            accepting = bool(
                restored_status.get("running")
                and restored_status.get("ready")
                and restored_status.get("healthy")
                and match is not False
                and verification
                in {
                    "runtime_verified",
                    "runtime_memory_observed",
                    "runtime_device_observed",
                }
            )
            result: dict[str, Any] = {
                "ok": accepting,
                "outcome": (
                    "restored_last_known_good"
                    if accepting
                    else "restore_unverified"
                ),
                "accepting_requests": accepting,
                "restored": accepting,
                "trigger": "replacement_failure",
                "original_error": original_error,
                "restored_model": snapshot.model_id,
                "restored_model_path": snapshot.path,
                "restored_deployment_id": restore_id,
                "placement_verification": verification,
                "placement_match": match,
                "message": message if isinstance(message, str) else None,
            }
            if not accepting:
                result["reason"] = (
                    "restored model did not reach operational verified placement"
                )
            return result
        except Exception as exc:  # noqa: BLE001 - preserve original failure
            return {
                "ok": False,
                "outcome": "restore_failed",
                "accepting_requests": False,
                "restored": False,
                "trigger": "replacement_failure",
                "original_error": original_error,
                "restored_model": snapshot.model_id,
                "restored_model_path": snapshot.path,
                "restored_deployment_id": restore_id,
                "reason": f"last-known-good restore failed: {exc}",
                "error": str(exc),
            }
        finally:
            # Nested recovery loads must not replace the failed candidate's
            # diagnostic record that is reported to deployment history.
            with _lock:
                load_diag["attempts"] = attempts
                _load_diagnostics = load_diag
                if outer_progress_monitor is not None:
                    _load_progress_monitor = outer_progress_monitor
                _active_load_wait_monitor = None

    _emit_stage(
        _load_lifecycle.STAGE_VALIDATING_MODEL,
        "Validating model path and GGUF metadata…",
    )
    _raise_if_cancelled()

    # Validate the candidate before touching a healthy server.
    _emit_stage(
        _load_lifecycle.STAGE_PLANNING_ALLOCATION,
        "Planning layer allocation and validating memory admission…",
    )
    _raise_if_cancelled()
    try:
        plan = prepare_launch_plan(
            path,
            meta,
            ctx,
            mode,
            rpc_targets=rpc_targets,
            refresh_rpc=refresh_rpc,
            phone_hosts=phone_hosts,
            joint_list_devices=joint_list_devices,
            profile=profile,
            coordinator_memory=coordinator_memory,
            load_mtp=load_mtp,
        )
    except _memory_admission.AdmissionError as exc:
        # Capacity/GGUF admission failures are deterministic; fail fast with a
        # structured error instead of waiting on health or worker recovery.
        record = _new_attempt(current_stage)
        _record_failed_admission(exc)
        _finish_attempt(
            record,
            reason="admission_rejected",
            error=str(exc),
            failure_category="resources",
            failed_phase=current_stage,
        )
        _finalize_early_monitor_failure("resources", str(exc))
        _sync_diagnostics(
            status="failed",
            final_error=str(exc),
            attempts=attempts,
            failure_category="resources",
            final_failure_category="resources",
            failed_phase=current_stage,
            classification=progress_monitor.classification(),
        )
        raise
    except Exception as exc:
        record = _new_attempt(current_stage)
        _finish_attempt(
            record,
            reason="planning_failed",
            error=str(exc),
            failure_category="allocation_plan",
            failed_phase=current_stage,
        )
        planning_category = _fallback_failure_category(str(exc))
        _finalize_early_monitor_failure(planning_category, str(exc))
        _sync_diagnostics(
            status="failed",
            final_error=str(exc),
            attempts=attempts,
            failure_category=planning_category,
            final_failure_category=planning_category,
            failed_phase=current_stage,
            classification=progress_monitor.classification(),
        )
        # Preserve the working server when the new candidate cannot be validated.
        recovery_error = _attempt_load_time_recovery(
            load_error=str(exc),
            observer=load_failure_observer,
            last_known_good=last_known_good,
        )
        if recovery_error is not None:
            _sync_diagnostics(
                status="failed",
                final_error=str(exc),
                recovery=recovery_error.recovery_result,
                attempts=attempts,
            )
            raise recovery_error from exc
        raise
    try:
        _admit_plan(plan)
    except _memory_admission.AdmissionError as exc:
        record = _new_attempt(current_stage)
        _finish_attempt(
            record,
            reason="admission_rejected",
            error=str(exc),
            failure_category="resources",
            failed_phase=current_stage,
        )
        _finalize_early_monitor_failure("resources", str(exc))
        _sync_diagnostics(
            status="failed",
            final_error=str(exc),
            attempts=attempts,
            failure_category="resources",
            final_failure_category="resources",
            failed_phase=current_stage,
            classification=progress_monitor.classification(),
        )
        raise
    _emit_stage(
        _load_lifecycle.STAGE_CONNECTING_WORKERS,
        "Connecting RPC workers with the validated launch plan…",
    )
    _raise_if_cancelled()

    with _lock:
        running = _proc is not None and _proc.poll() is None
        loaded_snap = dict(_loaded) if _loaded else None
        ready = bool(_ready)
        actual_snap = dict(_actual_allocation) if _actual_allocation else None

    candidate = dict(plan["candidate"])
    if actual_snap is not None and model_reuse_compatible(
        {**loaded_snap, "actual_placement": actual_placement_fingerprint(actual_snap)}
        if loaded_snap
        else None,
        {**candidate, "actual_placement": actual_placement_fingerprint(actual_snap)},
        ready=ready,
    ):
        try:
            progress_monitor.finish_success()
        except Exception:  # noqa: BLE001
            pass
        return f"{meta.get('name') or path.name} is already loaded on {llama_base_url()}."
    if running and model_reuse_compatible(loaded_snap, candidate, ready=ready):
        try:
            progress_monitor.finish_success()
        except Exception:  # noqa: BLE001
            pass
        return f"{meta.get('name') or path.name} is already loaded on {llama_base_url()}."

    displaced_last_good: LastKnownGoodSnapshot | None = None
    if running:
        if last_known_good is not None:
            displaced_last_good = last_known_good
        unload()

    last_error = "load failed"
    automatic_fallback_enabled = bool(
        mobile_policy.policy_settings().get("automatic_fallback", True)
    )
    fallback_attempts_remaining = 0
    attempt = 0
    while attempt <= retries + fallback_attempts_remaining + resolved_stall_replan_retries:
        if attempt > 0:
            record = _new_attempt(_load_lifecycle.STAGE_PLANNING_ALLOCATION)
            current_retry_context = stall_state.get("pending_retry_context")
            stall_state["pending_retry_context"] = None
            stall_state["current_retry_context"] = current_retry_context
            if isinstance(current_retry_context, Mapping):
                record["excluded_endpoint"] = current_retry_context.get(
                    "excluded_endpoint"
                )
                record["excluded_endpoints"] = list(stall_state["excluded_endpoints"])
                retry_map = current_retry_context.get("retry")
                if isinstance(retry_map, Mapping):
                    record["retry"] = deepcopy(dict(retry_map))

            def _finish_stall_plan_failure(
                exc: Exception,
                *,
                reason_code: str,
                failure_category: str,
                message: str,
            ) -> None:
                cleanup = _safe_cleanup()
                excluded_list = list(stall_state["excluded_endpoints"])
                retry_record = {
                    **dict(record.get("retry") or {}),
                    "outcome": "failed",
                    "succeeded": False,
                    "reason": reason_code,
                    "error": str(message),
                    "final_attempt": record.get("attempt"),
                }
                record["retry"] = retry_record
                for prev in attempts:
                    if prev is record or prev.get("stall_diagnostics") is None:
                        continue
                    prev_retry = dict(prev.get("retry") or {})
                    prev_retry.update(
                        {
                            "outcome": "failed",
                            "succeeded": False,
                            "reason": reason_code,
                            "error": str(message),
                            "final_attempt": record.get("attempt"),
                            "final_placement": None,
                        }
                    )
                    prev["retry"] = prev_retry
                retry_result = {
                    "attempted": True,
                    "count": int(stall_state["replans_used"]),
                    "limit": resolved_stall_replan_retries,
                    "succeeded": False,
                    "failed": True,
                    "outcome": "failed",
                    "reason": reason_code,
                    "error": str(message),
                    "failed_endpoint": stall_state.get("failed_endpoint"),
                    "excluded_endpoint": stall_state.get("failed_endpoint"),
                    "excluded_endpoints": excluded_list,
                    "failure_category": failure_category,
                    "final_attempt": record.get("attempt"),
                    "final_placement": None,
                }
                stall_state["retry_result"] = retry_result
                stall_state["final_failure_category"] = failure_category
                stall_state["final_failure_message"] = str(message)
                _finish_attempt(
                    record,
                    reason=reason_code,
                    error=str(message),
                    cleanup=cleanup,
                    failure_category=failure_category,
                    failed_phase=record.get("stage") or current_stage,
                    excluded_endpoint=stall_state.get("failed_endpoint"),
                    retry=retry_record,
                    final_placement=None,
                )
                try:
                    progress_monitor.record_retry_result(
                        retry_result,
                        excluded_endpoint=stall_state.get("failed_endpoint"),
                    )
                except Exception:  # noqa: BLE001
                    pass
                _sync_diagnostics(
                    status="failed",
                    final_error=str(message),
                    attempts=attempts,
                    stall_diagnostics=stall_state.get("stall_diagnostics"),
                    failed_endpoint=stall_state.get("failed_endpoint"),
                    failure_category=stall_state.get("failure_category"),
                    final_failure_category=failure_category,
                    failed_phase=stall_state.get("failed_phase"),
                    last_progress=stall_state.get("last_progress"),
                    retry_result=retry_result,
                    final_placement=None,
                    excluded_endpoints=excluded_list,
                    classification=load_progress_snapshot().get("classification"),
                )

            excluded_kwargs: dict[str, Any] = {}
            if stall_state["excluded_endpoints"]:
                excluded_kwargs["excluded_endpoints"] = list(
                    stall_state["excluded_endpoints"]
                )
            try:
                plan = prepare_launch_plan(
                    path,
                    meta,
                    ctx,
                    mode,
                    rpc_targets=rpc_targets,
                    refresh_rpc=refresh_rpc,
                    phone_hosts=phone_hosts,
                    joint_list_devices=joint_list_devices,
                    profile=profile,
                    coordinator_memory=coordinator_memory,
                    load_mtp=load_mtp,
                    **excluded_kwargs,
                )
            except _memory_admission.AdmissionError as exc:
                if current_retry_context:
                    _record_failed_admission(exc)
                    excluded_list = list(stall_state["excluded_endpoints"])
                    message = (
                        "Insufficient capacity after excluding stalled endpoint(s) "
                        f"{', '.join(excluded_list)}: {exc}"
                    )
                    last_error = message
                    _finish_stall_plan_failure(
                        exc,
                        reason_code="stall_replan_capacity_insufficient",
                        failure_category="resources",
                        message=message,
                    )
                    break
                _record_failed_admission(exc)
                _finish_attempt(record, reason="admission_rejected", error=str(exc))
                raise
            except Exception as exc:  # noqa: BLE001
                if current_retry_context:
                    excluded_list = list(stall_state["excluded_endpoints"])
                    raw_message = str(exc)
                    lower = raw_message.lower()
                    capacity_failure = any(
                        token in lower
                        for token in (
                            "does not fit",
                            "capacity",
                            "insufficient",
                            "memory",
                            "admission",
                            "deficit",
                            "no rpc devices",
                            "no qualified devices",
                            "no launch endpoints",
                        )
                    )
                    failure_category = (
                        "resources" if capacity_failure else "allocation_plan"
                    )
                    reason_code = (
                        "stall_replan_capacity_insufficient"
                        if capacity_failure
                        else "stall_replan_planning_failed"
                    )
                    message = (
                        ("Insufficient capacity" if capacity_failure else "Fresh placement plan failed")
                        + f" after excluding stalled endpoint(s) {', '.join(excluded_list)}: "
                        + raw_message
                    )
                    last_error = message
                    _finish_stall_plan_failure(
                        exc,
                        reason_code=reason_code,
                        failure_category=failure_category,
                        message=message,
                    )
                    break
                last_error = str(exc)
                _finish_attempt(record, reason="planning_failed", error=last_error)
                break
            try:
                _admit_plan(plan)
            except _memory_admission.AdmissionError as exc:
                if current_retry_context:
                    excluded_list = list(stall_state["excluded_endpoints"])
                    message = (
                        "Insufficient capacity after excluding stalled endpoint(s) "
                        f"{', '.join(excluded_list)}: {exc}"
                    )
                    last_error = message
                    _finish_stall_plan_failure(
                        exc,
                        reason_code="stall_replan_capacity_insufficient",
                        failure_category="resources",
                        message=message,
                    )
                    break
                _finish_attempt(record, reason="admission_rejected", error=str(exc))
                raise
            if current_retry_context and stall_state["excluded_endpoints"]:
                excluded_norm = {
                    normalize_endpoint(ep)
                    for ep in stall_state["excluded_endpoints"]
                }
                planned_eps = {
                    normalize_endpoint(ep) for ep in _plan_endpoints(plan)
                }
                overlap = sorted(excluded_norm & planned_eps)
                if overlap:
                    message = (
                        "Fresh placement plan still includes excluded stalled "
                        f"endpoint(s) {', '.join(overlap)}; refusing same-placement retry."
                    )
                    last_error = message
                    _finish_stall_plan_failure(
                        RuntimeError(message),
                        reason_code="stall_replan_includes_excluded_endpoint",
                        failure_category="allocation_plan",
                        message=message,
                    )
                    break

        membership = plan["membership"]
        placement = plan["placement"]
        tensor_split = plan["tensor_split"]
        rpc = plan["rpc"]
        # Launch only the devices selected by the placement plan. Membership
        # still records every device returned by the joint probe, while the
        # tensor split and --device list must have matching cardinality.
        devices = list(placement.get("predicted_devices") or plan["devices"])
        if attempt == 0:
            record = _new_attempt(_load_lifecycle.STAGE_CONNECTING_WORKERS)
        else:
            record["stage"] = _load_lifecycle.STAGE_CONNECTING_WORKERS
        record["started_at"] = time.time()
        _remember_active_deployment(
            attempt=record["attempt"], stage=_load_lifecycle.STAGE_CONNECTING_WORKERS
        )
        _emit_stage(
            _load_lifecycle.STAGE_CONNECTING_WORKERS,
            "Connecting RPC workers and launching llama-server…",
        )
        try:
            _raise_if_cancelled()
        except LoadCancelled:
            cleanup = _safe_cleanup()
            _finish_attempt(
                record,
                reason="cancelled",
                error="Load cancelled by operator.",
                cleanup=cleanup,
                cancelled=True,
            )
            raise
        # Pre-deployment mobile gate: evidence preflight + live RPC shape check
        # and optional bounded small-model canary.  Fail closed and, when
        # automatic fallback is enabled, quarantine the failed phone and replan
        # without it.
        preflight = _admit_mobile_preflight(
            placement,
            membership=membership,
            canary_runner=mobile_canary_runner,
            path=path,
            ctx=ctx,
        )
        record["mobile_preflight"] = deepcopy(dict(preflight))
        if not preflight.get("ok"):
            failed_reason = str(
                preflight.get("failure_reason")
                or "mobile preflight failed (fail closed)"
            )
            failed_code = str(
                preflight.get("failure_code") or "mobile_worker_not_qualified"
            )
            _mark_mobile_placement_failed(
                placement,
                reason=failed_reason,
                code=failed_code,
                phase="canary_preflight",
                quarantine=True,
            )
            last_error = f"Mobile worker preflight failed: {failed_reason}"
            if preflight.get("failed_endpoints") and not automatic_fallback_enabled:
                last_error = (
                    f"{last_error}; automatic_fallback is disabled — refusing to "
                    "silently drop failed mobile worker(s)"
                )
            cleanup = _safe_cleanup()
            _finish_attempt(
                record,
                reason="mobile_preflight_failed",
                error=last_error,
                cleanup=cleanup,
            )
            if automatic_fallback_enabled and preflight.get("failed_endpoints"):
                record["mobile_fallback"] = "replan_without_failed_mobile"
                fallback_attempts_remaining = max(
                    fallback_attempts_remaining, len(preflight.get("failed_endpoints") or [])
                )
                attempt += 1
                continue
            break
        if preflight.get("required"):
            mobile_runtime.note_planned(placement, phase="preflight_passed")
        try:
            _start_server_process(
                path,
                rpc,
                ctx,
                tensor_split,
                placement,
                meta,
                mode,
                devices,
                membership=membership,
                phone_hosts=phone_hosts,
            )
        except _memory_admission.AdmissionError as exc:
            _record_failed_admission(exc)
            cleanup = _safe_cleanup()
            _finish_attempt(
                record, reason="admission_rejected", error=str(exc), cleanup=cleanup
            )
            if displaced_last_good is not None and _allow_recovery:
                restore_result = _try_generic_restore(
                    displaced_last_good, original_error=str(exc)
                )
                if restore_result is not None:
                    _sync_diagnostics(
                        status="failed",
                        final_error=str(exc),
                        recovery=restore_result,
                        attempts=attempts,
                    )
                    if not restore_result.get("accepting_requests"):
                        with _deployment_lock:
                            _deployment["state"] = "FAILED"
                            _deployment["last_error"] = (
                                f"{exc}; {restore_result.get('reason') or 'last-known-good restore failed'}"
                            )
                            _deployment["last_failure_at"] = time.time()
                    raise LoadRecoveryError(str(exc), restore_result) from exc
            raise
        except (OSError, ValueError) as exc:
            last_error = str(exc)
            cleanup = _safe_cleanup()
            failed_mobile = _mark_mobile_placement_failed(
                placement,
                reason=last_error,
                code="process_start_failed",
                phase="load",
                quarantine=True,
            )
            if failed_mobile and not automatic_fallback_enabled:
                last_error = (
                    f"{last_error}; mobile worker(s) "
                    f"{[item.get('endpoint') for item in failed_mobile]} failed and "
                    "automatic_fallback is disabled — refusing to silently drop them"
                )
            _finish_attempt(
                record,
                reason="process_start_failed",
                error=last_error,
                cleanup=cleanup,
            )
            if failed_mobile and automatic_fallback_enabled:
                record["mobile_fallback"] = "replan_without_failed_mobile"
                fallback_attempts_remaining = max(
                    fallback_attempts_remaining, len(failed_mobile)
                )
                attempt += 1
                time.sleep(0.5)
                continue
            if failed_mobile and not automatic_fallback_enabled:
                break
            if attempt < retries:
                attempt += 1
                time.sleep(0.5)
                continue
            break
        with _lock:
            if record.get("pid") is None and isinstance(_active_deployment, dict):
                active_pid = _active_deployment.get("pid")
                if isinstance(active_pid, int):
                    record["pid"] = active_pid
        _emit_stage(
            _load_lifecycle.STAGE_ALLOCATING_BUFFERS,
            "Allocating RPC buffers and transferring model weights…",
        )
        try:
            progress_monitor.configure_wait(
                coordinator_provider=progress_coordinator_provider
                or _coordinator_observation,
                worker_telemetry_provider=progress_worker_telemetry_provider,
                poll_interval_s=progress_poll_interval_s,
                sample_interval_s=progress_sample_interval_s,
                config=progress_config,
            )
            progress_monitor.update_endpoints(
                _plan_endpoints(plan),
                _plan_device_rows(plan),
                worker_telemetry_provider=progress_worker_telemetry_provider,
                threshold_mib=progress_threshold_mib,
            )
            coordinator_pid = None
            with _lock:
                proc_now = _proc
                if proc_now is not None and proc_now.poll() is None:
                    raw_pid = getattr(proc_now, "pid", None)
                    if isinstance(raw_pid, int) and not isinstance(raw_pid, bool) and raw_pid > 0:
                        coordinator_pid = raw_pid
            if coordinator_pid is not None:
                progress_monitor.set_pid(coordinator_pid)
                record["pid"] = record.get("pid") or coordinator_pid
        except Exception:  # noqa: BLE001 - telemetry must never break a load
            pass

        # Capture an immediate live sample before the first health poll so state
        # requests and mocked wait tests see endpoint/coordinator telemetry.
        try:
            progress_monitor.sample(now=progress_monitor._now())
        except Exception:  # noqa: BLE001 - telemetry must never break a load
            pass

        # Give logs a moment; health poll also watches readiness regex.
        per_attempt_timeout = (
            wait_timeout if retries == 0 else min(wait_timeout, max(30.0, wait_timeout / (retries + 1)))
        )
        _active_load_wait_monitor = progress_monitor
        try:
            poll_ready = _poll_health(per_attempt_timeout, cancel_check)
        finally:
            _active_load_wait_monitor = None
        stall_trigger = (
            progress_monitor.consume_stall_trigger() if not poll_ready else None
        )
        if (
            stall_trigger is None
            and not poll_ready
            and not _is_cancelled()
            and resolved_stall_recovery_enabled
        ):
            try:
                evaluated = progress_monitor.classification()
                evaluated_category = str(evaluated.get("category") or "")
                evaluated_evidence = (
                    evaluated.get("evidence")
                    if isinstance(evaluated.get("evidence"), Mapping)
                    else {}
                )
                if (
                    evaluated_category
                    in {
                        load_stall.CATEGORY_STALLED_RPC_ENDPOINT,
                        load_stall.CATEGORY_STALLED_UNATTRIBUTED,
                        load_stall.CATEGORY_MEMORY_PRESSURE,
                        load_stall.CATEGORY_DISK_IO_BOTTLENECK,
                    }
                    and evaluated_evidence.get("inactivity_window_exceeded")
                ):
                    stall_trigger = {
                        "classification": evaluated,
                        "diagnostics": progress_monitor.diagnostic_snapshot(),
                        "at": evaluated.get("at"),
                    }
            except Exception:  # noqa: BLE001
                stall_trigger = None
        if poll_ready:
            _emit_stage(
                _load_lifecycle.STAGE_TRANSFERRING_WEIGHTS,
                "Model weights loaded; initializing inference context…",
            )
            _emit_stage(
                _load_lifecycle.STAGE_INITIALIZING_CONTEXT,
                "Initializing runtime context…",
            )
            _emit_stage(
                _load_lifecycle.STAGE_VERIFYING_PLACEMENT,
                "Verifying runtime placement evidence…",
            )
            _reset_deployment_healthy()
            refresh_actual_allocation()
            # runtime_process_allocation() takes _lock internally, so it must
            # never be called from inside a _lock critical section.
            with _lock:
                proc_now = _proc
                runtime_pid = (
                    proc_now.pid
                    if proc_now is not None and proc_now.poll() is None
                    else None
                )
                need_runtime_allocation = _actual_allocation is None and runtime_pid is not None
            if need_runtime_allocation:
                runtime_actual = runtime_process_allocation(runtime_pid, placement)
                if runtime_actual is not None:
                    with _lock:
                        if _actual_allocation is None:
                            runtime_actual = dict(runtime_actual)
                            runtime_actual.setdefault("observed_at", time.time())
                            runtime_actual.setdefault("process", {"pid": runtime_pid})
                            _actual_allocation = runtime_actual
            with _lock:
                if _actual_allocation is None:
                    # Newer llama.cpp builds may omit per-layer allocation
                    # lines while still proving a successful model load. A
                    # health poll is readiness evidence only. Keep it
                    # distinct and never copy planned layer counts into
                    # observed_layers/layers.
                    selected = list(placement.get("predicted_devices") or [])
                    _actual_allocation = {
                        "tensor_split": tensor_split or "",
                        "devices": [
                            {
                                "id": str(row.get("id") or ""),
                                "runtime_device_id": str(
                                    row.get("runtime_device_id") or row.get("id") or ""
                                ),
                                "device_key": row.get("device_key")
                                or row.get("backend_id"),
                                "endpoint": normalize_endpoint(
                                    str(row.get("endpoint") or "")
                                ),
                                "placement_index": row.get("placement_index"),
                                "observed_layers": None,
                                "layers_observed": False,
                                "layers": None,
                            }
                            for row in selected
                        ],
                        "source": "health_verified",
                        "verification": "health_verified",
                        "evidence": "health_poll_after_accepted_launch",
                        "device_observed": False,
                        "layers_observed": False,
                        "memory_observed": False,
                        "observed_at": time.time(),
                    }
                if isinstance(_actual_allocation, dict):
                    _actual_allocation.setdefault(
                        "deployment_id", resolved_deployment_id
                    )
                    _actual_allocation.setdefault("model_id", meta.get("id"))
                    _actual_allocation.setdefault("model_path", str(path))
                    _actual_allocation.setdefault(
                        "process",
                        {"pid": runtime_pid} if runtime_pid is not None else None,
                    )
                if _loaded is not None:
                    _loaded["deployment_id"] = resolved_deployment_id
                    _loaded["attempt"] = record["attempt"]
                    _loaded["actual_placement"] = actual_placement_fingerprint(
                        _actual_allocation
                    )
                if isinstance(_active_deployment, dict):
                    _active_deployment.update(
                        {
                            "attempt": record["attempt"],
                            "stage": _load_lifecycle.STAGE_VERIFYING_PLACEMENT,
                            "pid": runtime_pid,
                        }
                    )
                actual_for_qualification = (
                    dict(_actual_allocation) if _actual_allocation else None
                )
            match_for_qualification = placement_match(placement, actual_for_qualification)
            verification_for_qualification = placement_verification(
                actual_for_qualification, match_for_qualification
            )
            if canary_runner is not None:
                _emit_stage(
                    _load_lifecycle.STAGE_RUNNING_CANARY,
                    "Running a short generation canary before declaring readiness…",
                )
                try:
                    _raise_if_cancelled()
                except LoadCancelled:
                    cleanup = _safe_cleanup()
                    _finish_attempt(
                        record,
                        reason="cancelled",
                        error="Load cancelled by operator.",
                        cleanup=cleanup,
                        cancelled=True,
                    )
                    raise
                canary_model = str(
                    (_loaded or {}).get("name")
                    or meta.get("name")
                    or meta.get("id")
                    or path.name
                )
                canary_timeout = min(60.0, max(15.0, float(wait_timeout) / 4.0))
                try:
                    canary_result = canary_runner(
                        llama_base_url(),
                        canary_model,
                        timeout=canary_timeout,
                    )
                except Exception as exc:  # noqa: BLE001 - canary failure is structured
                    canary_result = {
                        "ok": False,
                        "model": canary_model,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                canary_map = (
                    dict(canary_result)
                    if isinstance(canary_result, Mapping)
                    else {"ok": bool(canary_result)}
                )
                canary_map.setdefault("model", canary_model)
                with _lock:
                    _canary_evidence = dict(canary_map)
                if not canary_map.get("ok"):
                    last_error = "Inference canary failed: " + str(
                        canary_map.get("error") or "no completion was returned"
                    )
                    with _lock:
                        _error = last_error
                    cleanup = _safe_cleanup()
                    failed_mobile = _mark_mobile_placement_failed(
                        placement,
                        reason=last_error,
                        code="canary_failed",
                        phase="canary",
                        quarantine=True,
                    )
                    if failed_mobile and not automatic_fallback_enabled:
                        last_error = (
                            f"{last_error}; mobile worker(s) failed and automatic_fallback "
                            "is disabled — refusing to silently drop them"
                        )
                    _finish_attempt(
                        record,
                        reason="canary_failed",
                        error=last_error,
                        cleanup=cleanup,
                        canary=canary_map,
                    )
                    if failed_mobile and automatic_fallback_enabled:
                        record["mobile_fallback"] = "replan_without_failed_mobile"
                        fallback_attempts_remaining = max(
                            fallback_attempts_remaining, len(failed_mobile)
                        )
                        attempt += 1
                        time.sleep(0.5)
                        continue
                    if failed_mobile and not automatic_fallback_enabled:
                        break
                    if attempt < retries:
                        attempt += 1
                        time.sleep(0.5)
                        continue
                    break
            if (
                actual_for_qualification is not None
                and match_for_qualification is True
                and verification_for_qualification == "runtime_verified"
            ):
                _qualify_loaded_workers(membership, placement=placement)
            _persist_coordinator_state()
            if _record_run is not None:
                try:
                    devices_cfg = placement.get("predicted_devices") or placement.get("devices") or []
                    _record_run(
                        str(meta.get("id") or path.name),
                        devices_cfg,
                        layer_split=tensor_split,
                        ctx=ctx,
                        notes=(
                            f"schedule_mode={mode};profile={membership.get('profile')};"
                            f"placement_match={placement_match(placement, _actual_allocation)}"
                        ),
                    )
                except Exception:  # noqa: BLE001 — never fail load on telemetry
                    pass
            if mobile_runtime.placement_mobile_endpoints(placement):
                mobile_runtime.note_serving(placement)
            final_placement = _placement_summary(placement, plan=plan)
            retry_context = stall_state.get("current_retry_context")
            stalled_attempt_records = [
                prev
                for prev in attempts
                if prev is not record and prev.get("stall_diagnostics") is not None
            ]
            if stall_state["replans_used"] > 0:
                for prev in stalled_attempt_records:
                    prev["final_placement"] = deepcopy(final_placement) if final_placement else None
                    prev_retry = dict(prev.get("retry") or {})
                    prev_retry.update(
                        {
                            "outcome": "succeeded",
                            "succeeded": True,
                            "retry_attempt": record["attempt"],
                            "final_attempt": record["attempt"],
                            "final_placement": deepcopy(final_placement)
                            if final_placement
                            else None,
                        }
                    )
                    prev["retry"] = prev_retry
                if isinstance(retry_context, Mapping):
                    record_retry = dict(record.get("retry") or {})
                    record_retry.update(
                        {
                            "outcome": "succeeded",
                            "succeeded": True,
                            "final_attempt": record["attempt"],
                            "final_placement": deepcopy(final_placement)
                            if final_placement
                            else None,
                        }
                    )
                    record["retry"] = record_retry
                retry_result = {
                    "attempted": True,
                    "count": int(stall_state["replans_used"]),
                    "retry_count": int(stall_state["replans_used"]),
                    "limit": resolved_stall_replan_retries,
                    "succeeded": True,
                    "failed": False,
                    "outcome": "succeeded",
                    "reason": None,
                    "error": None,
                    "failed_endpoint": stall_state.get("failed_endpoint"),
                    "excluded_endpoint": stall_state.get("failed_endpoint"),
                    "excluded_endpoints": list(stall_state["excluded_endpoints"]),
                    "failure_category": stall_state.get("failure_category"),
                    "final_attempt": record["attempt"],
                    "final_placement": deepcopy(final_placement)
                    if final_placement
                    else None,
                }
                stall_state["retry_result"] = retry_result
                stall_state["final_placement"] = final_placement
                stall_state["final_failure_category"] = None
                stall_state["final_failure_message"] = None
            else:
                retry_result = None
                stall_state["final_placement"] = final_placement
            record["final_placement"] = (
                deepcopy(final_placement) if final_placement else None
            )
            _emit_stage(_load_lifecycle.STAGE_READY, "Model is ready.")
            with _lock:
                if isinstance(_active_deployment, dict):
                    _active_deployment["stage"] = _load_lifecycle.STAGE_READY
            record["status"] = "succeeded"
            record["finished_at"] = time.time()
            record["duration_s"] = round(
                max(0.0, record["finished_at"] - float(record["started_at"])), 3
            )
            try:
                monitor_snapshot = progress_monitor.finish_success(
                    final_placement=final_placement,
                    retry_result=retry_result,
                    excluded_endpoints=list(stall_state["excluded_endpoints"]),
                )
            except Exception:  # noqa: BLE001
                monitor_snapshot = None
            classification_value = (
                (monitor_snapshot or {}).get("classification")
                if isinstance(monitor_snapshot, Mapping)
                else None
            ) or load_progress_snapshot().get("classification")
            _sync_diagnostics(
                status="succeeded",
                final_error=None,
                finished_at=time.time(),
                attempts=attempts,
                stall_diagnostics=stall_state.get("stall_diagnostics"),
                failed_endpoint=stall_state.get("failed_endpoint"),
                failure_category=stall_state.get("failure_category"),
                final_failure_category=None,
                failed_phase=stall_state.get("failed_phase"),
                last_progress=stall_state.get("last_progress")
                or _last_progress_summary_from_snapshot(monitor_snapshot),
                retry_result=stall_state.get("retry_result"),
                final_placement=final_placement,
                excluded_endpoints=list(stall_state["excluded_endpoints"]),
                classification=classification_value,
            )
            return (
                f"{meta.get('name') or path.name} is served at {llama_base_url()} "
                f"(RPC layer split, mode={mode}, profile={membership.get('profile')})."
            )

        if stall_trigger is not None and not _is_cancelled():
            trigger_classification = (
                dict(stall_trigger.get("classification") or {})
                if isinstance(stall_trigger, Mapping)
                and isinstance(stall_trigger.get("classification"), Mapping)
                else {}
            )
            if not trigger_classification:
                snapshot_for_classification = progress_monitor.diagnostic_snapshot()
                trigger_classification = (
                    dict(snapshot_for_classification.get("classification") or {})
                    if isinstance(snapshot_for_classification, Mapping)
                    else {}
                )
            stall_snapshot = (
                dict(stall_trigger.get("diagnostics") or {})
                if isinstance(stall_trigger, Mapping)
                and isinstance(stall_trigger.get("diagnostics"), Mapping)
                else progress_monitor.capture_stall_diagnostics()
            )
            try:
                stall_snapshot["classification"] = load_stall._json_safe(
                    trigger_classification
                )
            except Exception:  # noqa: BLE001
                pass
            category = str(
                trigger_classification.get("category")
                or load_stall.CATEGORY_STALLED_UNATTRIBUTED
            )
            stalled_endpoint = trigger_classification.get("stalled_endpoint")
            failed_endpoint = (
                str(stalled_endpoint)
                if isinstance(stalled_endpoint, str) and stalled_endpoint.strip()
                else None
            )
            failed_phase = current_stage
            last_progress_summary = _last_progress_summary_from_snapshot(
                stall_snapshot
            )
            inactivity_s = None
            classification_evidence = (
                trigger_classification.get("evidence")
                if isinstance(trigger_classification.get("evidence"), Mapping)
                else {}
            )
            if isinstance(classification_evidence.get("inactivity_s"), (int, float)):
                inactivity_s = float(classification_evidence.get("inactivity_s"))
            stall_error_base = f"Load stalled ({category})"
            if inactivity_s is not None:
                stall_error_base += (
                    f" after {inactivity_s:g}s without observed progress"
                )
            stall_error_base += ": " + str(
                trigger_classification.get("reason")
                or "no observed load progress within inactivity window"
            )
            if failed_endpoint:
                stall_error_base += f" [endpoint {failed_endpoint}]"

            cleanup = _safe_cleanup()
            cleanup_note = ""
            if isinstance(cleanup, Mapping):
                cleanup_note = (
                    f" Cleanup {cleanup.get('reason')} "
                    f"exit code {cleanup.get('exit_code')}."
                )
                if cleanup.get("process_gone") is False:
                    cleanup_note += (
                        " Coordinator process was not verified gone after cleanup."
                    )
            elif cleanup is None:
                cleanup_note = " Cleanup result unavailable."

            quarantine_info: dict[str, Any] | None = None
            if failed_endpoint:
                quarantine_info = _quarantine_stalled_endpoint(
                    failed_endpoint,
                    category=category,
                    reason=f"{category}: {trigger_classification.get('reason') or 'load stall'}",
                    phase=failed_phase,
                    placement=placement if isinstance(placement, Mapping) else None,
                    device_rows=devices,
                )

            retry_planned = False
            retry_reason: str | None = None
            excluded_norms = {
                normalize_endpoint(str(ep))
                for ep in stall_state["excluded_endpoints"]
            }
            if not resolved_stall_recovery_enabled:
                retry_reason = "stall_recovery_disabled"
            elif not failed_endpoint:
                retry_reason = "no_endpoint_attributed"
            elif normalize_endpoint(failed_endpoint) in excluded_norms:
                retry_reason = "endpoint_already_excluded"
            elif stall_state["replans_used"] >= resolved_stall_replan_retries:
                retry_reason = "stall_replan_limit_reached"
            else:
                retry_planned = True

            stall_state["stall_diagnostics"] = load_stall._json_safe(
                deepcopy(stall_snapshot)
            )
            stall_state["failed_endpoint"] = failed_endpoint
            stall_state["failure_category"] = category
            stall_state["failed_phase"] = failed_phase
            stall_state["last_progress"] = load_stall._json_safe(
                deepcopy(last_progress_summary)
                if isinstance(last_progress_summary, Mapping)
                else None
            )
            try:
                progress_monitor.note_stall_attempt(
                    stall_diagnostics=stall_snapshot,
                    failed_endpoint=failed_endpoint,
                    failure_category=category,
                    failed_phase=failed_phase,
                    last_progress=last_progress_summary,
                    excluded_endpoint=failed_endpoint,
                )
            except Exception:  # noqa: BLE001
                pass

            if retry_planned:
                stall_state["replans_used"] += 1
                if (
                    failed_endpoint
                    and failed_endpoint not in stall_state["excluded_endpoints"]
                ):
                    stall_state["excluded_endpoints"].append(failed_endpoint)
                retry_index = int(stall_state["replans_used"])
                retry_record = {
                    "is_retry": True,
                    "kind": "stall_replan",
                    "planned": True,
                    "stall_replan_index": retry_index,
                    "retry_index": retry_index,
                    "retry_of_attempt": record["attempt"],
                    "retry_attempt": record["attempt"] + 1,
                    "excluded_endpoint": failed_endpoint,
                    "excluded_endpoints": list(stall_state["excluded_endpoints"]),
                    "outcome": "pending",
                    "succeeded": None,
                    "reason": "stall_detected",
                }
                retry_result_pending = {
                    "attempted": True,
                    "count": retry_index,
                    "retry_count": retry_index,
                    "limit": resolved_stall_replan_retries,
                    "succeeded": None,
                    "failed": None,
                    "outcome": "pending",
                    "reason": "stall_detected",
                    "error": None,
                    "failed_endpoint": failed_endpoint,
                    "excluded_endpoint": failed_endpoint,
                    "excluded_endpoints": list(stall_state["excluded_endpoints"]),
                    "failure_category": category,
                    "final_attempt": None,
                    "final_placement": None,
                }
                stall_state["retry_result"] = retry_result_pending
                stall_state["pending_retry_context"] = {
                    "kind": "stall_replan",
                    "from_attempt": record["attempt"],
                    "retry_index": retry_index,
                    "excluded_endpoint": failed_endpoint,
                    "previous_failure_category": category,
                    "retry": deepcopy(retry_record),
                }
                record["retry"] = retry_record
                record["quarantine"] = quarantine_info
                stall_error = (
                    stall_error_base
                    + cleanup_note
                    + f" Retrying on remaining verified workers with "
                    f"stalled endpoint(s) excluded: {', '.join(stall_state['excluded_endpoints'])}."
                )
                _finish_attempt(
                    record,
                    reason="stalled_load",
                    error=stall_error,
                    cleanup=cleanup,
                    cancelled=False,
                    failure_category=category,
                    failed_phase=failed_phase,
                    stall_diagnostics=stall_snapshot,
                    excluded_endpoint=failed_endpoint,
                    retry=retry_record,
                    final_placement=None,
                )
                try:
                    progress_monitor.record_retry_result(
                        retry_result_pending,
                        excluded_endpoint=failed_endpoint,
                    )
                except Exception:  # noqa: BLE001
                    pass
                _sync_diagnostics(
                    status="running",
                    final_error=None,
                    attempts=attempts,
                    stall_diagnostics=stall_state["stall_diagnostics"],
                    failed_endpoint=failed_endpoint,
                    failure_category=category,
                    failed_phase=failed_phase,
                    last_progress=stall_state["last_progress"],
                    retry_result=retry_result_pending,
                    final_placement=None,
                    excluded_endpoints=list(stall_state["excluded_endpoints"]),
                    classification=trigger_classification,
                )
                last_error = stall_error
                attempt += 1
                continue

            retry_result_final = {
                "attempted": bool(stall_state["replans_used"] > 0),
                "count": int(stall_state["replans_used"]),
                "retry_count": int(stall_state["replans_used"]),
                "limit": resolved_stall_replan_retries,
                "succeeded": False,
                "failed": True,
                "outcome": "failed" if stall_state["replans_used"] else "not_attempted",
                "reason": retry_reason,
                "error": None,
                "failed_endpoint": failed_endpoint,
                "excluded_endpoint": failed_endpoint,
                "excluded_endpoints": list(stall_state["excluded_endpoints"]),
                "failure_category": category,
                "final_attempt": record["attempt"],
                "final_placement": None,
            }
            stall_state["retry_result"] = retry_result_final
            stall_state["final_failure_category"] = category
            stall_state["final_failure_message"] = stall_error_base + cleanup_note
            retry_record = {
                "is_retry": False,
                "kind": "stall_replan",
                "planned": False,
                "reason": retry_reason,
                "excluded_endpoint": failed_endpoint,
                "excluded_endpoints": list(stall_state["excluded_endpoints"]),
                "outcome": "not_attempted",
                "succeeded": False,
                "retry_of_attempt": record["attempt"],
                "final_attempt": record["attempt"],
                "final_placement": None,
            }
            for prev in attempts:
                if prev is record or prev.get("stall_diagnostics") is None:
                    continue
                prev_retry = dict(prev.get("retry") or {})
                prev_retry.update(
                    {
                        "outcome": "failed",
                        "succeeded": False,
                        "reason": retry_reason or category,
                        "final_attempt": record["attempt"],
                        "final_placement": None,
                    }
                )
                prev["retry"] = prev_retry
            record["retry"] = retry_record
            record["quarantine"] = quarantine_info
            stall_error = (
                stall_error_base
                + cleanup_note
                + (
                    f" Automatic stall replan not attempted: {retry_reason}."
                    if retry_reason
                    else " Automatic stall replan unavailable."
                )
            )
            _finish_attempt(
                record,
                reason="stalled_load",
                error=stall_error,
                cleanup=cleanup,
                cancelled=False,
                failure_category=category,
                failed_phase=failed_phase,
                stall_diagnostics=stall_snapshot,
                excluded_endpoint=failed_endpoint,
                retry=retry_record,
                final_placement=None,
            )
            try:
                progress_monitor.record_retry_result(
                    retry_result_final,
                    excluded_endpoint=failed_endpoint,
                )
                progress_monitor.finish_failure(
                    classification=trigger_classification,
                    stall_diagnostics=stall_snapshot,
                    failed_endpoint=failed_endpoint,
                    failed_phase=failed_phase,
                    last_progress=last_progress_summary,
                    retry_result=retry_result_final,
                    final_placement=None,
                    excluded_endpoints=list(stall_state["excluded_endpoints"]),
                )
            except Exception:  # noqa: BLE001
                pass
            _sync_diagnostics(
                status="failed",
                final_error=stall_error,
                attempts=attempts,
                stall_diagnostics=stall_state["stall_diagnostics"],
                failed_endpoint=failed_endpoint,
                failure_category=category,
                final_failure_category=category,
                failed_phase=failed_phase,
                last_progress=stall_state["last_progress"],
                retry_result=retry_result_final,
                final_placement=None,
                excluded_endpoints=list(stall_state["excluded_endpoints"]),
                classification=trigger_classification,
            )
            last_error = stall_error
            break

        if _is_cancelled():
            cleanup = _safe_cleanup()
            pending_retry = stall_state.get("retry_result")
            if isinstance(pending_retry, Mapping) and pending_retry.get("outcome") == "pending":
                cancelled_retry = dict(pending_retry)
                cancelled_retry.update(
                    {
                        "outcome": "cancelled",
                        "succeeded": False,
                        "failed": False,
                        "reason": "cancelled_by_operator",
                    }
                )
                stall_state["retry_result"] = cancelled_retry
                for prev in attempts:
                    if prev is record or prev.get("stall_diagnostics") is None:
                        continue
                    prev_retry = dict(prev.get("retry") or {})
                    prev_retry.update(
                        {
                            "outcome": "cancelled",
                            "succeeded": False,
                            "reason": "cancelled_by_operator",
                        }
                    )
                    prev["retry"] = prev_retry
            cancel_snapshot = None
            try:
                cancel_snapshot = progress_monitor.finish_cancelled(
                    reason="Load cancelled by operator."
                )
            except Exception:  # noqa: BLE001
                cancel_snapshot = None
            cancel_classification = (
                (cancel_snapshot or {}).get("classification")
                if isinstance(cancel_snapshot, Mapping)
                else None
            ) or load_stall.default_classification(
                category=load_stall.CATEGORY_CANCELLED,
                reason="Load cancelled by operator.",
            )
            cancel_retry_record = {
                "is_retry": False,
                "planned": False,
                "reason": "cancelled_by_operator",
                "outcome": "not_attempted",
                "succeeded": False,
            }
            if isinstance(record.get("retry"), Mapping):
                cancel_retry_record = dict(record.get("retry"))
                cancel_retry_record.update(
                    {
                        "outcome": "cancelled",
                        "succeeded": False,
                        "reason": "cancelled_by_operator",
                        "final_attempt": record.get("attempt"),
                        "final_placement": None,
                    }
                )
            _finish_attempt(
                record,
                reason="cancelled",
                error="Load cancelled by operator.",
                cleanup=cleanup,
                cancelled=True,
                failure_category="cancelled",
                failed_phase=current_stage,
                retry=cancel_retry_record,
            )
            _sync_diagnostics(
                status="cancelled",
                final_error=None,
                finished_at=time.time(),
                attempts=attempts,
                stall_diagnostics=stall_state.get("stall_diagnostics"),
                failed_endpoint=stall_state.get("failed_endpoint"),
                failure_category="cancelled",
                final_failure_category="cancelled",
                failed_phase=stall_state.get("failed_phase") or current_stage,
                last_progress=stall_state.get("last_progress")
                or _last_progress_summary_from_snapshot(cancel_snapshot),
                retry_result=stall_state.get("retry_result"),
                final_placement=stall_state.get("final_placement"),
                excluded_endpoints=list(stall_state["excluded_endpoints"]),
                classification=cancel_classification,
            )
            raise LoadCancelled("Load cancelled by operator.")
        tail = log_tail(12)
        current_retry_context = stall_state.get("current_retry_context")
        with _lock:
            proc_now = _proc
            code = proc_now.poll() if proc_now else None
            pid_now = proc_now.pid if proc_now is not None else None
            _error = f"llama-server did not become ready (exit {code})."
            last_error = _error
        refresh_actual_allocation()
        cleanup = _safe_cleanup()
        timed_out = code is None
        failure_reason = "timeout" if timed_out else "exited_before_ready"
        if timed_out:
            last_error = (
                f"{last_error} Timed out waiting for readiness after "
                f"{per_attempt_timeout:g}s."
            )
        if isinstance(cleanup, dict) and cleanup.get("exit_code") is not None:
            last_error = (
                f"{last_error} Cleanup {cleanup.get('reason')} "
                f"exit code {cleanup.get('exit_code')}."
            )
        detail = "\n".join(tail)
        last_error = last_error + (f"\n{detail}" if detail else "")
        snapshot_before_failure = None
        try:
            snapshot_before_failure = progress_monitor.diagnostic_snapshot()
        except Exception:  # noqa: BLE001
            snapshot_before_failure = None
        base_classification = (
            snapshot_before_failure.get("classification")
            if isinstance(snapshot_before_failure, Mapping)
            else None
        )
        if timed_out:
            final_failure_category = "timeout"
            base_category = (
                str(base_classification.get("category") or "")
                if isinstance(base_classification, Mapping)
                else ""
            )
            if base_category in {
                load_stall.CATEGORY_STALLED_RPC_ENDPOINT,
                load_stall.CATEGORY_STALLED_UNATTRIBUTED,
                load_stall.CATEGORY_MEMORY_PRESSURE,
                load_stall.CATEGORY_DISK_IO_BOTTLENECK,
            }:
                final_classification = load_stall._json_safe(
                    dict(base_classification)
                )
            else:
                final_classification = _final_failure_classification(
                    final_failure_category,
                    last_error,
                    base=base_classification
                    if isinstance(base_classification, Mapping)
                    else None,
                )
        else:
            final_failure_category = load_stall.CATEGORY_COORDINATOR_FAILURE
            base_category = (
                str(base_classification.get("category") or "")
                if isinstance(base_classification, Mapping)
                else ""
            )
            if base_category == load_stall.CATEGORY_COORDINATOR_FAILURE:
                final_classification = load_stall._json_safe(
                    dict(base_classification)
                )
            else:
                final_classification = _final_failure_classification(
                    final_failure_category,
                    last_error,
                    base=base_classification
                    if isinstance(base_classification, Mapping)
                    else None,
                )
        failed_mobile = _mark_mobile_placement_failed(
            placement,
            reason=last_error,
            code=failure_reason,
            phase="load",
            quarantine=True,
        )
        if failed_mobile and not automatic_fallback_enabled:
            last_error = (
                f"{last_error}; mobile worker(s) "
                f"{[item.get('endpoint') for item in failed_mobile]} failed and "
                "automatic_fallback is disabled — refusing to silently drop them"
            )
        retry_record = None
        if isinstance(current_retry_context, Mapping):
            retry_record = dict(record.get("retry") or {})
            retry_record.update(
                {
                    "outcome": "failed",
                    "succeeded": False,
                    "reason": failure_reason,
                    "error": last_error,
                    "final_attempt": record["attempt"],
                    "final_placement": None,
                }
            )
            record["retry"] = retry_record
            retry_result_failed = {
                "attempted": True,
                "count": int(stall_state["replans_used"]),
                "retry_count": int(stall_state["replans_used"]),
                "limit": resolved_stall_replan_retries,
                "succeeded": False,
                "failed": True,
                "outcome": "failed",
                "reason": failure_reason,
                "error": last_error,
                "failed_endpoint": stall_state.get("failed_endpoint"),
                "excluded_endpoint": stall_state.get("failed_endpoint"),
                "excluded_endpoints": list(stall_state["excluded_endpoints"]),
                "failure_category": final_failure_category,
                "final_attempt": record["attempt"],
                "final_placement": None,
            }
            stall_state["retry_result"] = retry_result_failed
            for prev in attempts:
                if prev is record or prev.get("stall_diagnostics") is None:
                    continue
                prev_retry = dict(prev.get("retry") or {})
                prev_retry.update(
                    {
                        "outcome": "failed",
                        "succeeded": False,
                        "reason": failure_reason,
                        "error": last_error,
                        "final_attempt": record["attempt"],
                        "final_placement": None,
                    }
                )
                prev["retry"] = prev_retry
        stall_state["final_failure_category"] = final_failure_category
        stall_state["final_failure_message"] = last_error
        try:
            progress_monitor.finish_failure(
                classification=final_classification,
                failure_reason=last_error,
                stall_diagnostics=stall_state.get("stall_diagnostics"),
                failed_endpoint=stall_state.get("failed_endpoint"),
                failed_phase=stall_state.get("failed_phase") or current_stage,
                last_progress=_last_progress_summary_from_snapshot(
                    snapshot_before_failure
                )
                or stall_state.get("last_progress"),
                retry_result=stall_state.get("retry_result"),
                final_placement=stall_state.get("final_placement"),
                excluded_endpoints=list(stall_state["excluded_endpoints"]),
            )
        except Exception:  # noqa: BLE001
            pass
        _finish_attempt(
            record,
            reason=failure_reason,
            error=last_error,
            cleanup=cleanup,
            timed_out=timed_out,
            timeout_s=per_attempt_timeout if timed_out else None,
            process={
                "pid": pid_now,
                "exit_code": (
                    cleanup.get("exit_code")
                    if isinstance(cleanup, dict)
                    else code
                ),
                "exited_before_cleanup": code is not None,
            },
            failure_category=final_failure_category,
            failed_phase=current_stage,
            stall_diagnostics=record.get("stall_diagnostics"),
            excluded_endpoint=(
                current_retry_context.get("excluded_endpoint")
                if isinstance(current_retry_context, Mapping)
                else record.get("excluded_endpoint")
            ),
            retry=retry_record,
            final_placement=None,
        )
        _sync_diagnostics(
            final_error=last_error,
            attempts=attempts,
            stall_diagnostics=stall_state.get("stall_diagnostics"),
            failed_endpoint=stall_state.get("failed_endpoint"),
            failure_category=(
                stall_state.get("failure_category") or final_failure_category
            ),
            final_failure_category=final_failure_category,
            failed_phase=stall_state.get("failed_phase") or current_stage,
            last_progress=stall_state.get("last_progress")
            or _last_progress_summary_from_snapshot(snapshot_before_failure),
            retry_result=stall_state.get("retry_result"),
            final_placement=stall_state.get("final_placement"),
            excluded_endpoints=list(stall_state["excluded_endpoints"]),
            classification=final_classification,
        )
        # Bounded retry with a fresh plan; no Ollama fallback / quant change.
        if failed_mobile and automatic_fallback_enabled:
            record["mobile_fallback"] = "replan_without_failed_mobile"
            fallback_attempts_remaining = max(
                fallback_attempts_remaining, len(failed_mobile)
            )
            attempt += 1
            time.sleep(0.5)
            continue
        if failed_mobile and not automatic_fallback_enabled:
            break
        if attempt < retries:
            attempt += 1
            time.sleep(0.5)
            continue
        break

    with _lock:
        _error = last_error
    final_category_fallback = (
        stall_state.get("final_failure_category")
        or stall_state.get("failure_category")
        or _fallback_failure_category(last_error)
    )
    stall_state["final_failure_category"] = final_category_fallback
    monitor_snapshot_after_loop = None
    try:
        if progress_monitor.active:
            snapshot_after_loop = progress_monitor.diagnostic_snapshot()
            base_after_loop = (
                snapshot_after_loop.get("classification")
                if isinstance(snapshot_after_loop, Mapping)
                else None
            )
            classification_after_loop = _final_failure_classification(
                final_category_fallback,
                last_error,
                base=base_after_loop if isinstance(base_after_loop, Mapping) else None,
            )
            monitor_snapshot_after_loop = progress_monitor.finish_failure(
                classification=classification_after_loop,
                failure_reason=last_error,
                stall_diagnostics=stall_state.get("stall_diagnostics"),
                failed_endpoint=stall_state.get("failed_endpoint"),
                failed_phase=stall_state.get("failed_phase") or current_stage,
                last_progress=stall_state.get("last_progress")
                or _last_progress_summary_from_snapshot(snapshot_after_loop),
                retry_result=stall_state.get("retry_result"),
                final_placement=stall_state.get("final_placement"),
                excluded_endpoints=list(stall_state["excluded_endpoints"]),
            )
        else:
            monitor_snapshot_after_loop = progress_monitor.diagnostic_snapshot()
    except Exception:  # noqa: BLE001
        monitor_snapshot_after_loop = None
    classification_after_loop_value = (
        (monitor_snapshot_after_loop or {}).get("classification")
        if isinstance(monitor_snapshot_after_loop, Mapping)
        else None
    )
    if classification_after_loop_value is None:
        try:
            classification_after_loop_value = progress_monitor.classification()
        except Exception:  # noqa: BLE001
            classification_after_loop_value = None
    _sync_diagnostics(
        status="failed",
        final_error=last_error,
        attempts=attempts,
        stall_diagnostics=stall_state.get("stall_diagnostics"),
        failed_endpoint=stall_state.get("failed_endpoint"),
        failure_category=(
            stall_state.get("failure_category") or final_category_fallback
        ),
        final_failure_category=final_category_fallback,
        failed_phase=stall_state.get("failed_phase") or current_stage,
        last_progress=stall_state.get("last_progress")
        or _last_progress_summary_from_snapshot(monitor_snapshot_after_loop),
        retry_result=stall_state.get("retry_result"),
        final_placement=stall_state.get("final_placement"),
        excluded_endpoints=list(stall_state["excluded_endpoints"]),
        classification=classification_after_loop_value,
    )
    recovery_error = _attempt_load_time_recovery(
        load_error=last_error,
        observer=load_failure_observer,
        last_known_good=last_known_good,
    )
    if recovery_error is not None:
        _sync_diagnostics(
            status="failed",
            final_error=last_error,
            recovery=recovery_error.recovery_result,
            attempts=attempts,
        )
        raise recovery_error
    if _allow_recovery and displaced_last_good is not None:
        restore_result = _try_generic_restore(
            displaced_last_good, original_error=last_error
        )
        if restore_result is not None:
            _sync_diagnostics(
                status="failed",
                final_error=last_error,
                recovery=restore_result,
                attempts=attempts,
            )
            if not restore_result.get("accepting_requests"):
                with _deployment_lock:
                    _deployment["state"] = "FAILED"
                    _deployment["last_error"] = (
                        f"{last_error}; {restore_result.get('reason') or 'last-known-good restore failed'}"
                    )
                    _deployment["last_failure_at"] = time.time()
            raise LoadRecoveryError(last_error, restore_result)
    with _lock:
        proc_now = _proc
        alive_healthy = (
            proc_now is not None
            and proc_now.poll() is None
            and bool(_ready)
        )
    if not alive_healthy:
        with _deployment_lock:
            _deployment["state"] = "FAILED"
            _deployment["last_error"] = last_error
            _deployment["last_failure_at"] = time.time()
    raise RuntimeError(last_error)

def load_diagnostics() -> dict | None:
    """Return a defensive copy of the latest load attempt diagnostics."""
    with _lock:
        if not isinstance(_load_diagnostics, dict):
            return None
        return deepcopy(_load_diagnostics)


last_load_failure_details = load_diagnostics


def log_tail(limit: int = 20) -> list[str]:
    with _lock:
        return list(_log_lines[-limit:])


def status_dict() -> dict:
    with _lock:
        proc = _proc
        alive = proc is not None and proc.poll() is None
        pid = proc.pid if alive and proc else None
        raw_loaded = dict(_loaded) if _loaded else None
        placement = dict(_placement) if _placement else None
        actual = dict(_actual_allocation) if _actual_allocation else None
        membership = dict(_launch_membership) if _launch_membership else None
        persisted_pid = _persisted_pid
        ready = bool(_ready and alive)
        rpc = _rpc_used
        tensor_split = _tensor_split
        schedule_mode = _schedule_mode
        error = _error
        admission = dict(_admission_evidence) if _admission_evidence else None
        canary = dict(_canary_evidence) if _canary_evidence else None
        load_tail = list(_log_lines[-24:])
        allocation_log = list(_allocation_lines[-24:])
        download = _model_manager.status()
        active_deployment = (
            dict(_active_deployment) if isinstance(_active_deployment, dict) else None
        )
        diagnostics = (
            deepcopy(_load_diagnostics) if isinstance(_load_diagnostics, dict) else None
        )
        persisted_loaded = deepcopy(raw_loaded) if raw_loaded else None
        # A dead/absent process has no active deployment placement. Preserve
        # the old snapshot only as explicitly stale diagnostics, never as an
        # active model/placement/verification state.
        if not alive:
            loaded = None
            placement = None
            actual = None
            membership = None
            tensor_split = None
            rpc = None
            schedule_mode = None
        else:
            loaded = raw_loaded
            # Re-parse if we have logs but no actual yet for a live process.
            if actual is None and (allocation_log or load_tail):
                parsed = parse_actual_allocation(
                    list(_allocation_lines) + list(_log_lines),
                    placement=placement,
                )
                if parsed:
                    actual = dict(parsed)
                    actual.setdefault("observed_at", time.time())

    healthy = server_healthy()
    orphan = False
    # Adopt an externally started llama-server on the configured port.
    if not alive and healthy:
        orphan = True
        alive = True
        ready = True
        props = _orphan_props() or {}
        path = str(props.get("model_path") or props.get("model_alias") or "")
        if path:
            try:
                loaded = _meta_for_path(Path(path))
                loaded = {**loaded, "path": path}
            except OSError:
                loaded = {"id": Path(path).stem, "name": Path(path).name, "path": path}
        if pid is None:
            # Best-effort: Windows listener PID is owned by dashboard elsewhere.
            pid = None

    persisted_stale = bool(persisted_loaded) and not alive
    if persisted_stale:
        loaded = None
        placement = None
        actual = None
        membership = None
        tensor_split = None
        rpc = None
        schedule_mode = None
        ready = False
    if not alive:
        placement = None
        actual = None
        loaded = None
        membership = None
        tensor_split = None
        rpc = None
        schedule_mode = None
        ready = False

    identity: dict[str, Any] | None = None
    if alive:
        deployment = active_deployment or {}
        identity = {
            "deployment_id": (
                deployment.get("deployment_id")
                or (loaded or {}).get("deployment_id")
            ),
            "request_id": (
                deployment.get("request_id")
                or deployment.get("deployment_id")
                or (loaded or {}).get("deployment_id")
            ),
            "model_id": (loaded or {}).get("id") or deployment.get("model_id"),
            "model": (
                (loaded or {}).get("name")
                or deployment.get("model")
                or deployment.get("model_id")
            ),
            "model_path": (loaded or {}).get("path")
            or deployment.get("model_path"),
            "attempt": deployment.get("attempt")
            or (loaded or {}).get("attempt"),
            "process": {
                "pid": pid,
                "alive": pid is not None,
                "started_at": deployment.get("process_started_at")
                or deployment.get("started_at"),
            },
        }
    elif isinstance(diagnostics, dict):
        last_attempt = None
        raw_attempts = diagnostics.get("attempts")
        if isinstance(raw_attempts, list) and raw_attempts:
            candidate_attempt = raw_attempts[-1]
            if isinstance(candidate_attempt, Mapping):
                last_attempt = candidate_attempt
        identity = {
            "deployment_id": diagnostics.get("deployment_id"),
            "request_id": diagnostics.get("request_id")
            or diagnostics.get("deployment_id"),
            "model_id": diagnostics.get("model_id"),
            "model": diagnostics.get("model") or diagnostics.get("model_id"),
            "model_path": diagnostics.get("model_path"),
            "attempt": (last_attempt or {}).get("attempt"),
            "process": {
                "pid": (last_attempt or {}).get("pid"),
                "alive": False,
                "exit_code": (last_attempt or {}).get("exit_code"),
            },
        }

    if isinstance(actual, dict) and identity is not None:
        for key in ("deployment_id", "model_id", "model_path"):
            if identity.get(key) is not None and key not in actual:
                actual[key] = identity[key]
        if identity.get("process") is not None and "process" not in actual:
            actual["process"] = dict(identity["process"])

    match = placement_match(placement, actual) if alive else None
    verification = placement_verification(actual, match)
    if isinstance(actual, dict):
        actual.setdefault("verification", verification)
    predicted = None
    if placement:
        predicted = {
            "mode": placement.get("mode") or _schedule_mode,
            "tensor_split": placement.get("tensor_split"),
            "devices": placement.get("predicted_devices") or placement.get("devices"),
            "excluded": placement.get("excluded"),
            "estimated_time_ms": placement.get("estimated_time_ms"),
            "n_layers": placement.get("n_layers"),
            "admission": placement.get("admission"),
        }
    evidence_summary = _placement_evidence.build_placement_evidence(
        placement,
        actual,
        match=match,
        verification=verification,
        identity=identity,
    )
    try:
        binary = str(_server_binary())
    except FileNotFoundError:
        binary = str(LOCAL_LLAMA_SERVER)
    diag_session = str(_diag_session.path) if _diag_session else None
    try:
        diag_root = str(_diagnostics_root(MODELS_DIR)) if _diagnostics_root else str(MODELS_DIR / "diagnostics")
    except TypeError:
        diag_root = str(MODELS_DIR / "diagnostics")

    model_name = _model_label(loaded, (loaded or {}).get("path", "") if loaded else "")
    # A live, healthy coordinator with verified runtime placement is the
    # authoritative truth. Do not let an earlier failed recovery attempt keep
    # the deployment circuit open and quarantine its own serving workers.
    if (
        alive
        and healthy
        and ready
        and match is True
        and verification == "runtime_verified"
    ):
        _reset_deployment_healthy()
    deployment = deployment_status()
    restart = restart_plan()
    import recovery

    return {
        "binary": binary,
        "host": LLAMA_SERVER_HOST,
        "port": LLAMA_SERVER_PORT,
        "url": llama_base_url(),
        "running": alive,
        "ready": ready,
        "healthy": healthy if alive else False,
        "deployment": deployment,
        "restart": restart,
        "recovery": recovery.recovery_status(),
        "orphan": orphan,
        "pid": pid,
        "persisted_pid": persisted_pid,
        "state_source": (
            "live_process" if pid is not None
            else "persisted_snapshot_stale" if persisted_stale
            else "persisted_snapshot" if loaded
            else "none"
        ),
        # UI expects a string id/name for chat + status line.
        "model": model_name or None,
        "model_info": loaded,
        "persisted_model_info": persisted_loaded if persisted_stale else None,
        "deployment_id": (identity or {}).get("deployment_id"),
        "profile": (loaded or {}).get("profile") or (membership or {}).get("profile"),
        "membership": membership,
        "rpc": rpc,
        "tensor_split": tensor_split,
        "schedule_mode": schedule_mode or (placement or {}).get("mode"),
        "placement": placement,
        "predicted": predicted,
        "actual": actual,
        "actual_allocation": actual,
        "placement_match": match,
        "placement_verification": verification,
        "requested_placement": evidence_summary.get("requested"),
        "observed_placement": evidence_summary.get("observed"),
        "verified_placement": evidence_summary.get("verified"),
        "placement_evidence": evidence_summary,
        "admission": admission,
        "canary": canary,
        "load_diagnostics": diagnostics,
        "last_load_failure": diagnostics,
        "load_progress": load_progress_snapshot(),
        "error": error,
        "log_tail": load_tail,
        "allocation_log": allocation_log,
        "models_dir": str(MODELS_DIR),
        "download": download,
        "diagnostics_dir": diag_root,
        "diagnostics_session": diag_session,
    }


def start_download(model_id: str) -> None:
    """Start a resumable, verified server-side model download."""
    _model_manager.start(model_id)


def openai_sse_to_ndjson_lines(chunks: Iterable[bytes]) -> Iterator[bytes]:
    """Convert OpenAI chat completion SSE into dashboard NDJSON (Ollama-shaped)."""
    buffer = ""
    eval_count = 0
    prompt_tokens = 0
    completion_tokens = 0
    for chunk in chunks:
        buffer += chunk.decode(errors="replace")
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            line = line.strip()
            if not line or not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                final = {
                    "done": True,
                    "message": {"role": "assistant", "content": ""},
                    "eval_count": completion_tokens or eval_count,
                    "prompt_eval_count": prompt_tokens,
                }
                yield (json.dumps(final) + "\n").encode()
                return
            try:
                event = json.loads(payload)
            except json.JSONDecodeError:
                continue
            usage = event.get("usage") or {}
            if usage:
                prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
            choices = event.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            text = delta.get("content") or ""
            if delta.get("reasoning_content"):
                text += delta["reasoning_content"]
            if text:
                eval_count += 1
                out = {
                    "done": False,
                    "message": {"role": "assistant", "content": text},
                }
                yield (json.dumps(out) + "\n").encode()
    final = {
        "done": True,
        "message": {"role": "assistant", "content": ""},
        "eval_count": completion_tokens or eval_count,
        "prompt_eval_count": prompt_tokens,
    }
    yield (json.dumps(final) + "\n").encode()


def parse_readiness_line(line: str) -> bool:
    return bool(READINESS_RE.search(line))


def parse_allocation_line(line: str) -> bool:
    return bool(ALLOCATION_RE.search(line))
