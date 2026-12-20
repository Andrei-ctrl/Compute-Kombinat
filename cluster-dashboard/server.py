#!/usr/bin/env python3
"""Local dashboard for the PrivateLM tailnet: machines, memory, and Ollama."""

from __future__ import annotations

import base64
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
import contextlib
import copy
import io
import json
import hmac
from datetime import datetime, timezone
import os
import platform
import re
import secrets
import shlex
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from xml.etree import ElementTree

HOST = os.environ.get("COMPUTE_KOMBINAT_BIND_HOST", "127.0.0.1")
PORT = int(os.environ.get("COMPUTE_KOMBINAT_PORT", "8787") or "8787")
MAX_BODY_BYTES = 8 * 1024 * 1024
MAX_ATTACHMENT_BYTES = 6 * 1024 * 1024
MAX_DECOMPRESSED_BYTES = 16 * 1024 * 1024
AUTH_TOKEN = os.environ.get("COMPUTE_KOMBINAT_AUTH_TOKEN", "")
TLS_CERT = os.environ.get("COMPUTE_KOMBINAT_TLS_CERT", "")
TLS_KEY = os.environ.get("COMPUTE_KOMBINAT_TLS_KEY", "")
TRUSTED_NETWORKS = os.environ.get("COMPUTE_KOMBINAT_TRUSTED_NETWORKS", "")
AUTOLOAD_MODEL = os.environ.get("COMPUTE_KOMBINAT_AUTOLOAD_MODEL", "").strip()
AUTOLOAD_CONTEXT = int(os.environ.get("COMPUTE_KOMBINAT_AUTOLOAD_CONTEXT", "2048") or "2048")
AUTOLOAD_MODE = os.environ.get("COMPUTE_KOMBINAT_AUTOLOAD_MODE", "fastest").strip()
AUTOLOAD_DELAY = float(os.environ.get("COMPUTE_KOMBINAT_AUTOLOAD_DELAY", "8") or "8")
MAX_EXTRACT_SECONDS = 5
MAX_CONCURRENT_JOBS = 2
_work_slots = threading.BoundedSemaphore(MAX_CONCURRENT_JOBS)
MAX_MESSAGES = 40
MAX_MESSAGE_CHARS = 100_000
CHAT_TOKEN_ESTIMATE_CHARS = 3
CHAT_MESSAGE_OVERHEAD_TOKENS = 4
CHAT_REQUEST_OVERHEAD_TOKENS = 8
CHAT_CONTEXT_SAFETY_MARGIN = 8
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
ROOT = Path(__file__).resolve().parent
_SOURCE_PATH = Path(__file__).resolve()
_BACKEND_STARTED_AT = datetime.now(timezone.utc).isoformat()
try:
    _LOADED_SOURCE_MTIME_NS = _SOURCE_PATH.stat().st_mtime_ns
    _LOADED_SOURCE_ERROR = None
except OSError as exc:
    _LOADED_SOURCE_MTIME_NS = -1
    _LOADED_SOURCE_ERROR = f"stat failed: {type(exc).__name__}: {exc}"


def _read_git_revision(path: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    revision = (proc.stdout or "").strip()
    return revision or None


def _read_release_version(path: Path) -> str | None:
    try:
        value = (path / "RELEASE_VERSION").read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return None
    return value or None


# Release metadata is read once at import so /api/state never spawns git.
_GIT_REVISION = _read_git_revision(ROOT)
_RELEASE_VERSION = _read_release_version(ROOT)
try:
    _SOURCE_BUILD_TIMESTAMP = (
        datetime.fromtimestamp(_LOADED_SOURCE_MTIME_NS / 1_000_000_000, timezone.utc).isoformat()
        if _LOADED_SOURCE_MTIME_NS >= 0
        else None
    )
except (OverflowError, OSError, ValueError):
    _SOURCE_BUILD_TIMESTAMP = None
_BACKEND_RUNTIME_VERSION = platform.python_version()
RELEASE_METADATA_ENV_PATH_KEYS = (
    "COMPUTE_KOMBINAT_RELEASE_METADATA_PATH",
    "RELEASE_METADATA_PATH",
)
RELEASE_METADATA_FILENAMES = ("release_metadata.json",)
_RELEASE_METADATA_FILE = None


def release_metadata_path(path: str | os.PathLike[str] | None = None) -> Path | None:
    """Resolve an optional deployed release metadata manifest path."""
    if path is not None and str(path).strip():
        return Path(path).expanduser()
    for key in RELEASE_METADATA_ENV_PATH_KEYS:
        raw = env(key)
        if raw:
            return Path(raw).expanduser()
    for directory in (ROOT, ROOT.parent):
        for name in RELEASE_METADATA_FILENAMES:
            candidate = directory / name
            if candidate.is_file():
                return candidate
    return None


def _read_release_metadata_file(path: Path | None) -> tuple[dict, str | None]:
    if path is None:
        return {}, None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
        return {}, str(path)
    if not isinstance(parsed, dict):
        return {}, str(path)
    return parsed, str(path)


def _release_text(value: object) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    return text or None


def release_metadata() -> dict:
    """Honest release identity metadata from env > manifest > source fallbacks.

    Contract for deploy/updater: write ``release_metadata.json`` beside
    ``server.py`` (or point ``COMPUTE_KOMBINAT_RELEASE_METADATA_PATH`` at one)
    with any of ``release_id``, ``release_version``, ``git_commit`` /
    ``git_revision`` and ``build_timestamp`` / ``source_build_timestamp``.
    Environment variables ``COMPUTE_KOMBINAT_RELEASE_ID``,
    ``COMPUTE_KOMBINAT_RELEASE_VERSION``, ``COMPUTE_KOMBINAT_GIT_COMMIT`` and
    ``COMPUTE_KOMBINAT_BUILD_TIMESTAMP`` override the manifest. Missing values
    stay ``None`` (never fabricated).
    """
    manifest_path = release_metadata_path()
    manifest, manifest_name = _read_release_metadata_file(manifest_path)
    release_id = _release_text(env("COMPUTE_KOMBINAT_RELEASE_ID")) or _release_text(
        manifest.get("release_id")
    )
    release_version = (
        _release_text(env("COMPUTE_KOMBINAT_RELEASE_VERSION"))
        or _release_text(manifest.get("release_version"))
        or _RELEASE_VERSION
    )
    git_commit = (
        _release_text(env("COMPUTE_KOMBINAT_GIT_COMMIT"))
        or _release_text(env("COMPUTE_KOMBINAT_GIT_REVISION"))
        or _release_text(manifest.get("git_commit"))
        or _release_text(manifest.get("git_revision"))
        or _GIT_REVISION
    )
    build_timestamp = (
        _release_text(env("COMPUTE_KOMBINAT_BUILD_TIMESTAMP"))
        or _release_text(env("COMPUTE_KOMBINAT_SOURCE_BUILD_TIMESTAMP"))
        or _release_text(manifest.get("build_timestamp"))
        or _release_text(manifest.get("source_build_timestamp"))
        or _SOURCE_BUILD_TIMESTAMP
    )
    sources: list[str] = []
    if env("COMPUTE_KOMBINAT_RELEASE_ID") or env("COMPUTE_KOMBINAT_RELEASE_VERSION") or env("COMPUTE_KOMBINAT_GIT_COMMIT") or env("COMPUTE_KOMBINAT_BUILD_TIMESTAMP"):
        sources.append("environment")
    if manifest:
        sources.append("release_metadata_file")
    if _RELEASE_VERSION:
        sources.append("RELEASE_VERSION")
    if _GIT_REVISION:
        sources.append("git_revision")
    if _SOURCE_BUILD_TIMESTAMP:
        sources.append("source_mtime")
    return {
        "release_id": release_id,
        "release_version": release_version,
        "git_commit": git_commit,
        "git_revision": git_commit,
        "build_timestamp": build_timestamp,
        "source_build_timestamp": build_timestamp,
        "release_metadata_path": manifest_name,
        "release_metadata_source": sources,
    }


MUSIC_DIR = ROOT.parent / "music"
_AUDIO_TYPES = {
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".flac": "audio/flac",
}


def music_file() -> Path | None:
    if not MUSIC_DIR.is_dir():
        return None
    # Prefer march.* when present; ignore backups (.bak) and empty placeholders.
    tracks = sorted(
        path for path in MUSIC_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in _AUDIO_TYPES
        and path.stat().st_size > 0
        and not path.name.lower().endswith(".bak")
    )
    preferred = [path for path in tracks if path.stem.lower() == "march"]
    if preferred:
        return preferred[0]
    return tracks[0] if tracks else None


sys.path.insert(0, str(ROOT))
from core_profile import (  # noqa: E402
    COLLECTIVE_PROFILE_NAME,
    CORE_PROFILE_NAME,
    SERVER_ONLY_PROFILE_NAME,
    get_collective_profile,
    get_core_profile,
    get_server_only_profile,
    normalize_launch_profile_name as _normalize_launch_profile_name,
)
import membership_policy as _device_policy  # noqa: E402
from launch_plan import normalize_schedule_mode as _normalize_schedule_mode_value  # noqa: E402
import distributed  # noqa: E402
from distributed import (  # noqa: E402
    LOAD_FAILURE_OBSERVATION_SOURCE,
    LoadCancelled,
    LoadFailureObservation,
    build_placement_preview,
    inference_session,
    inference_active_count,
    inspect_model_metadata,
    list_gguf_models,
    load_diagnostics as last_load_diagnostics,
    llama_base_url,
    load_model as load_llama_model,
    note_inference_failure,
    openai_sse_to_ndjson_lines,
    quarantined_worker_endpoint,
    recover_worker_loss,
    start_download as start_llama_download,
    server_healthy as llama_server_healthy,
    status_dict as llama_status,
    unload as unload_llama,
)
from watchdog import (  # noqa: E402
    HANDSHAKE_FAILED as WATCHDOG_HANDSHAKE_FAILED,
    build_workers_status,
    collect_candidates,
)
import worker_states  # noqa: E402
import mobile_qualification  # noqa: E402
import mobile_rpc_policy  # noqa: E402
import mobile_policy  # noqa: E402
import mobile_runtime  # noqa: E402
import mobile_telemetry  # noqa: E402
import mobile_worker_profiles  # noqa: E402
import mobile_canary  # noqa: E402
from recovery import LOSS_MID_GENERATION  # noqa: E402
from envfile import env  # noqa: E402
from layer_split import (  # noqa: E402
    SERVER_HOSTS,
    safety_margin_mib as _safety_margin_mib,
    schedule_layers,
)
import schedule_profiles as adaptive_schedule_profiles  # noqa: E402
from memory_accounting import (  # noqa: E402
    apply_host_memory_caps,
    cluster_capacity,
    correct_mobile_device_memory,
    estimate_mobile_available_mib,
)
from transport import normalize_transport  # noqa: E402
from worker_registry import WorkerRegistry, registry_store_path  # noqa: E402
from mdns_discovery import discover_privatelm_services  # noqa: E402
from security import (  # noqa: E402
    SESSION_COOKIE_NAME,
    authorize_admin_request,
    authorize_api_request,
    authorize_route_request,
    authorize_session_issuance,
    is_admin_route,
    is_loopback_host,
    issue_session,
    resolve_session_ttl,
    session_cookie_header,
    validate_bind_configuration,
    validate_tls_configuration,
)
import benchmark_runner  # noqa: E402
import deployment_history  # noqa: E402
import dashboard_presentation  # noqa: E402
from inference_canary import run_inference_canary  # noqa: E402
import load_lifecycle  # noqa: E402
OLLAMA = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
_TAILSCALE_DEFAULT = (
    shutil.which("tailscale")
    if os.name != "nt"
    else str(Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Tailscale" / "tailscale.exe")
)
TAILSCALE = Path(env("TAILSCALE_BIN") or _TAILSCALE_DEFAULT or "tailscale")
SSH_HOST = env("SSH_HOST")
RPC_ENDPOINTS = env("RPC_ENDPOINTS")
LAN_RPC_ENDPOINTS = env("LAN_RPC_ENDPOINTS")
TAILSCALE_RPC_ENDPOINTS = env("TAILSCALE_RPC_ENDPOINTS")
LLAMA_CLI = env("LLAMA_CLI")
LOCAL_LLAMA_CLI = env("LOCAL_LLAMA_CLI")
MODEL_PATH = env("MODEL_PATH")
PC_NAME = env("PC_NAME")
SERVER_NAME = env("SERVER_NAME")
PHONE_NAME = env("PHONE_NAME")
PHONE_HOST = env("PHONE_HOST")
PC_ENDPOINT = env("PC_ENDPOINT")
PHONE_ENDPOINT = env("PHONE_ENDPOINT")
SERVER_ENDPOINT = env("SERVER_ENDPOINT")
LAUNCH_PROFILE_NAME = (
    env("COMPUTE_KOMBINAT_LAUNCH_PROFILE", env("LAUNCH_PROFILE", CORE_PROFILE_NAME))
    or CORE_PROFILE_NAME
).strip().lower()
SERVER_PROBE_HOST = env("SERVER_PROBE_HOST")
SERVER_PROBE_PORT = int(env("SERVER_PROBE_PORT", "50053") or "50053")
PHONE_PROBE_HOST = env("PHONE_PROBE_HOST")
PHONE_PROBE_PORT = int(env("PHONE_PROBE_PORT", "50052") or "50052")
PC_PROBE_PORT = int(env("PC_PROBE_PORT", "50052") or "50052")
LAN_PEERS = env("LAN_PEERS")
TRANSPORT_MODE = env("TRANSPORT_MODE", "lan" if os.name != "nt" else "tailscale") or ("lan" if os.name != "nt" else "tailscale")
_WORKER_REGISTRY_ENV = env("COMPUTE_KOMBINAT_WORKER_REGISTRY_PATH") or env("WORKER_REGISTRY_PATH")
WORKER_REGISTRY_PATH = (
    str(registry_store_path(_WORKER_REGISTRY_ENV)) if _WORKER_REGISTRY_ENV else str(registry_store_path())
)
WORKER_REGISTRY = WorkerRegistry(WORKER_REGISTRY_PATH)
_DEPLOYMENT_HISTORY_ENV = env("DEPLOYMENT_HISTORY_PATH")
_BENCHMARK_DB_ENV = env("BENCHMARK_DB_PATH")
if not _BENCHMARK_DB_ENV and _DEPLOYMENT_HISTORY_ENV:
    # Keep benchmark and deployment history together when the deployment
    # routes mutable SQLite state to a writable persistent directory.
    _BENCHMARK_DB_ENV = str(
        Path(_DEPLOYMENT_HISTORY_ENV).expanduser().with_name("benchmarks.sqlite")
    )
DEPLOYMENT_HISTORY = deployment_history.DeploymentHistory(
    _DEPLOYMENT_HISTORY_ENV or None
)
LAYER_ENDPOINTS = {
    PC_NAME: PC_ENDPOINT,
    SERVER_NAME: SERVER_ENDPOINT,
    PHONE_NAME: PHONE_ENDPOINT,
}
LAYER_NAMES = {
    "gpu": "GTX 1050",
    "server-gpu": "GTX 960M",
    "pc-cpu": "CPU",
    "server-cpu": "CPU",
    "phone": "Phone GPU",
    "cpu": "CPU",
    "extra-gpu": "GPU",
    "extra-cpu": "CPU",
}

MOBILE_OS = {"android", "ios"}
LIVE_WORKER_TTL = 12.0
try:
    LLAMA_LOAD_TIMEOUT = max(
        30.0, float(env("COMPUTE_KOMBINAT_LOAD_TIMEOUT", "600") or "600")
    )
except (TypeError, ValueError):
    LLAMA_LOAD_TIMEOUT = 600.0
STATE_CACHE_TTL = 2.0

# Tailscale names we know how to describe. Anything else still appears.
ROLES = {
    PC_NAME: "This PC · Ollama and a CPU worker",
    SERVER_NAME: "Ubuntu server · llama.cpp",
}

# Not compute nodes — hide from the collective list.
HIDDEN_PEERS = {
    "cursor-agent",
    "cursor-cloud-agent",
}

_lock = threading.Lock()
_state_lock = threading.Lock()
_state_refresh_lock = threading.Lock()
_state_refreshing = False
SCHEDULE_MODES = (
    "fastest",
    "max_capacity",
    "balanced",
    "all_workers",
    "collective",
    "core",
)


def configured_launch_profile(name: str | None = None):
    """Resolve the explicit inference membership profile from configuration."""
    try:
        selected = _normalize_launch_profile_name(
            name if name is not None else (LAUNCH_PROFILE_NAME or CORE_PROFILE_NAME),
            default=CORE_PROFILE_NAME,
        )
    except ValueError as exc:
        raise ValueError(
            "COMPUTE_KOMBINAT_LAUNCH_PROFILE must be 'collective', 'core' or "
            "'server-only'."
        ) from exc
    if selected == COLLECTIVE_PROFILE_NAME:
        return get_collective_profile()
    if selected == CORE_PROFILE_NAME:
        return get_core_profile()
    if selected == SERVER_ONLY_PROFILE_NAME:
        return get_server_only_profile()
    raise ValueError(
        "COMPUTE_KOMBINAT_LAUNCH_PROFILE must be 'collective', 'core' or 'server-only'."
    )


def profile_refresh_scope(profile) -> str:
    name = str(getattr(profile, "name", "") or "").strip().lower()
    if name == SERVER_ONLY_PROFILE_NAME:
        return SERVER_ONLY_PROFILE_NAME
    if name == COLLECTIVE_PROFILE_NAME:
        return "all"
    return "core"

STATE_REFRESH_TIMEOUT = 45.0
MDNS_CACHE_TTL = 15.0
MDNS_STALE_TTL = 300.0
MDNS_STALE_AFTER = 45.0
_mdns_lock = threading.Lock()
_mdns_cache: dict = {"at": 0.0, "services": [], "last_seen": {}}
_state_refresh_generation = 0
_model_metadata_lock = threading.Lock()
_model_metadata_cache: dict[tuple[str, int, int], dict] = {}

_cache = {
    "rpc_at": 0.0,
    "rpc_observed_at": 0.0,
    "rpc": [],
    "rpc_probe_failures": {},
    "server": None,
    "state": None,
    "state_at": 0.0,
    "state_refresh_started_at": 0.0,
    "state_refresh_error": None,
    "endpoints": "",
    "extra": [],
    "scanned_ips": [],
    "live": [],
    "live_at": 0.0,
    "phone_hosts": set(),
    "schedule_mode": "fastest",
    "schedule_model": "",
    "schedule_ctx": 2048,
    "auto_distribute": True,
    "schedule_plan": None,
}
_job = {
    "running": False,
    "action": "",
    "ok": None,
    "message": "",
    "model": "",
    "stage": None,
    "started_at": None,
    "finished_at": None,
    "request_id": None,
    "cancel_requested": False,
    "cancelled": False,
    "hint": None,
    "failure": None,
}
CANCEL_LOAD = threading.Event()
# Local LAN workstations are trusted local operators by default so local
# models can be selected, deployed and chatted with without an access token.
# Set COMPUTE_KOMBINAT_ALLOW_TRUSTED_LAN_ADMIN=0 to restore token-gated admin.
ALLOW_TRUSTED_LAN_ADMIN = env("COMPUTE_KOMBINAT_ALLOW_TRUSTED_LAN_ADMIN", "1").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}


def _new_request_id() -> str:
    return f"dep-{int(time.time() * 1000):x}-{secrets.token_hex(4)}"


def _request_id_from_body(data: dict) -> str:
    raw = data.get("request_id") if isinstance(data, dict) else None
    if isinstance(raw, str):
        cleaned = raw.strip()
        if (
            cleaned
            and len(cleaned) <= 80
            and all(ch.isalnum() or ch in "._:-" for ch in cleaned)
        ):
            try:
                existing = DEPLOYMENT_HISTORY.get(cleaned)
            except Exception:  # noqa: BLE001 - history must not block deploy
                existing = None
            if existing is not None:
                # Never overwrite an earlier deployment/failure record when a
                # caller reuses a historical request id. Preserve it and start
                # a fresh diagnostic history entry.
                return _new_request_id()
            return cleaned
    return _new_request_id()


def _auth_status(headers: Mapping[str, str] | None, client_ip: str | None) -> dict:
    header_map = headers or {}
    authorization = header_map.get("Authorization")
    cookie = header_map.get("Cookie")
    viewer = authorize_api_request(
        HOST,
        AUTH_TOKEN,
        authorization,
        cookie,
        client_ip,
        TRUSTED_NETWORKS,
    )
    admin = authorize_admin_request(
        HOST,
        AUTH_TOKEN,
        authorization,
        cookie,
        client_ip,
        TRUSTED_NETWORKS,
        allow_trusted_networks_for_admin=ALLOW_TRUSTED_LAN_ADMIN,
    )
    return {
        "viewer": bool(viewer),
        "admin": bool(admin),
        "authenticated": bool(admin),
        "token_configured": bool(str(AUTH_TOKEN or "").strip()),
        "login_url": "/login",
        "role": "administrator" if admin else ("viewer" if viewer else "signed_out"),
    }


def _auth_required_payload(message: str | None = None) -> dict:
    return {
        "ok": False,
        "error": message or "Administrator authorization required: sign in to deploy or modify the cluster.",
        "admin_required": True,
        "auth_required": True,
        "login_url": "/login",
    }


def _benchmark_status_snapshot() -> dict | None:
    try:
        status = dict(llama_status())
    except Exception:  # noqa: BLE001
        return None
    try:
        version, _error = _llama_runtime_version(status)
    except Exception:  # noqa: BLE001
        version = None
    if version:
        status["runtime_version"] = version
    return status


BENCHMARK_RUNNER = benchmark_runner.BenchmarkRunner(
    db_path=Path(_BENCHMARK_DB_ENV) if _BENCHMARK_DB_ENV else None,
    status_provider=_benchmark_status_snapshot,
)


def _benchmark_verification_error_types():
    return (
        benchmark_runner.BenchmarkJobAlreadyRunningError,
        benchmark_runner.PlacementVerificationError,
    )


def benchmark_status_payload() -> dict:
    snapshot = BENCHMARK_RUNNER.status()
    state = str(snapshot.get("state") or "idle")
    running = state == "running"
    errors = snapshot.get("errors") or []
    error = None
    if state == "failed":
        error = str(errors[0]) if errors else str(snapshot.get("error") or "Benchmark failed.")
    message = {
        "idle": "Benchmark idle.",
        "running": "Benchmark running.",
        "completed": "Benchmark completed.",
        "failed": error or "Benchmark failed.",
        "cancelled": "Benchmark cancelled.",
    }.get(state, f"Benchmark state: {state}.")
    result = dict(snapshot)
    result.update(
        {
            "ok": state in {"idle", "completed"},
            "state": state,
            "status": state,
            "running": running,
            "error": error,
            "message": message,
            "model": snapshot.get("model_id") or snapshot.get("model"),
        }
    )
    return result


def benchmark_history_payload(limit: int = 100) -> dict:
    safe_limit = max(1, min(int(limit), 500))
    rows = BENCHMARK_RUNNER.history(limit=safe_limit)
    return {
        "ok": True,
        "schema_version": 1,
        "history": rows,
        "runs": rows,
        "status": benchmark_status_payload(),
    }


def benchmark_start_payload(data: dict) -> dict:
    status = _benchmark_status_snapshot()
    model = data.get("model")
    if not isinstance(model, str) or not model.strip():
        model = None
        if isinstance(status, Mapping):
            info = status.get("model_info") if isinstance(status.get("model_info"), Mapping) else {}
            model = info.get("id") or status.get("model") or None
    config = {
        key: value
        for key, value in data.items()
        if key not in {"model", "profile"}
    }
    config.setdefault("base_url", llama_base_url())
    runtime_version = status.get("runtime_version") if isinstance(status, Mapping) else None
    snapshot = BENCHMARK_RUNNER.start(
        model,
        config,
        placement_status=status,
        runtime_version=runtime_version,
    )
    state = str(snapshot.get("state") or "running")
    result = dict(snapshot)
    result.update(
        {
            "ok": True,
            "accepted": True,
            "state": state,
            "status": state,
            "running": True,
            "message": "Benchmark started.",
            "model": snapshot.get("model_id") or model,
        }
    )
    return result


def _invalidate_state_cache() -> None:
    """Force /api/state to observe a control-plane transition immediately."""
    with _lock:
        _cache["state_at"] = 0.0
        _cache["state_refresh_error"] = None


def _schedule_post_job_refresh() -> None:
    """Refresh once more after a model job publishes its final process state."""
    def refresh() -> None:
        time.sleep(2.0)
        _invalidate_state_cache()
        _schedule_state_refresh()

    threading.Thread(target=refresh, name="post-job-refresh", daemon=True).start()


def run(args: list[str], timeout: float = 12) -> subprocess.CompletedProcess:
    """Run a bounded diagnostic command.

    ``subprocess.run`` can wait indefinitely after a timeout when a child
    (for example ``ssh`` or ``llama-cli``) leaves a grandchild holding the
    stdout/stderr pipes. Start a process group on POSIX and terminate the
    whole group on timeout so background state refreshes cannot wedge.
    """
    kwargs: dict = {
        "capture_output": True,
        "text": True,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    else:
        kwargs["start_new_session"] = True
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **{k: v for k, v in kwargs.items() if k in {"creationflags", "start_new_session"}})
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        if os.name != "nt":
            try:
                os.killpg(proc.pid, 9)
            except OSError:
                pass
        try:
            proc.kill()
        except OSError:
            pass
        try:
            stdout, stderr = proc.communicate(timeout=2)
        except subprocess.TimeoutExpired:
            stdout, stderr = "", ""
        raise subprocess.TimeoutExpired(args, timeout, output=stdout, stderr=stderr)
    return subprocess.CompletedProcess(args, proc.returncode, stdout, stderr)


def memory_status() -> tuple[int, int]:
    if os.name != "nt":
        # SC_AVPHYS_PAGES reports MemFree (not MemAvailable) on Linux, which
        # can be only a few hundred MiB while reclaimable page cache makes
        # MemAvailable ~14 GiB. Prefer /proc/meminfo MemAvailable so host-RAM
        # pool caps reflect what the OS can actually allocate to a worker.
        try:
            fields: dict[str, int] = {}
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                key, sep, rest = line.partition(":")
                if not sep:
                    continue
                parts = rest.split()
                if parts and parts[0].isdigit():
                    fields[key.strip()] = int(parts[0]) * 1024
            total = fields.get("MemTotal")
            available = fields.get("MemAvailable")
            if available is None and "MemFree" in fields:
                available = (
                    fields.get("MemFree", 0)
                    + fields.get("Buffers", 0)
                    + fields.get("Cached", 0)
                )
            if total and available is not None:
                return int(total), int(max(0, min(available, total)))
        except (OSError, UnicodeError, ValueError):
            pass
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        total_pages = int(os.sysconf("SC_PHYS_PAGES"))
        available_pages = int(
            os.sysconf("SC_AVPHYS_PAGES")
            if "SC_AVPHYS_PAGES" in os.sysconf_names
            else os.sysconf("SC_PHYS_PAGES")
        )
        return page_size * total_pages, page_size * available_pages

    import ctypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    stat = MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
    return int(stat.ullTotalPhys), int(stat.ullAvailPhys)


def _coordinator_memory_evidence(total_bytes: int, available_bytes: int) -> dict | None:
    try:
        total_mib = float(total_bytes) / (1024.0 * 1024.0)
        available_mib = float(available_bytes) / (1024.0 * 1024.0)
    except (TypeError, ValueError):
        return None
    if total_mib <= 0 and available_mib <= 0:
        return None
    return {
        "available_mib": round(max(0.0, available_mib), 3),
        "total_mib": round(max(0.0, total_mib), 3),
        "source": "os_memory_status",
    }


def _current_coordinator_memory() -> dict | None:
    with _lock:
        state = _cache.get("state")
    if isinstance(state, Mapping):
        cached = state.get("coordinator_memory")
        if isinstance(cached, Mapping) and cached:
            return dict(cached)
    try:
        total, available = memory_status()
    except Exception:  # noqa: BLE001 - coordinator evidence is optional
        return None
    return _coordinator_memory_evidence(total, available)


def port_open(host: str, port: int, timeout: float = 1.2) -> bool:
    try:
        with socket.create_connection((host, port), timeout):
            return True
    except OSError:
        return False


def backend_info_payload() -> dict:
    current_mtime_ns = -1
    errors = [_LOADED_SOURCE_ERROR] if _LOADED_SOURCE_ERROR else []
    try:
        current_mtime_ns = _SOURCE_PATH.stat().st_mtime_ns
    except OSError as exc:
        errors.append(f"stat failed: {type(exc).__name__}: {exc}")
    else:
        try:
            _SOURCE_PATH.read_bytes()
        except OSError as exc:
            errors.append(f"read failed: {type(exc).__name__}: {exc}")
    stale = (
        _LOADED_SOURCE_MTIME_NS < 0
        or current_mtime_ns < 0
        or current_mtime_ns != _LOADED_SOURCE_MTIME_NS
        or bool(errors)
    )
    try:
        transport_mode = normalize_transport(TRANSPORT_MODE)
        transport_config_error = None
    except ValueError as exc:
        transport_mode = "tailscale"
        transport_config_error = str(exc)
    llama_runtime_version = _cached_llama_runtime_version()
    metadata = release_metadata()
    expected_rpc_protocol = getattr(
        _device_policy, "DEFAULT_EXPECTED_RPC_PROTOCOL", "12.0.0"
    )
    return {
        "api_schema_version": 2,
        "schema_version": 2,
        "source_stale": stale,
        "loaded_source_mtime_ns": _LOADED_SOURCE_MTIME_NS,
        "current_source_mtime_ns": current_mtime_ns,
        "started_at": _BACKEND_STARTED_AT,
        "source_error": "; ".join(errors) if errors else None,
        "transport_mode": transport_mode,
        "transport_config_error": transport_config_error,
        # Additive release metadata (API schema v2 keys above are preserved).
        "release_id": metadata["release_id"],
        "release_version": metadata["release_version"],
        "git_revision": metadata["git_revision"],
        "git_commit": metadata["git_commit"],
        "source_build_timestamp": metadata["source_build_timestamp"],
        "source_timestamp": metadata["source_build_timestamp"],
        "build_timestamp": metadata["build_timestamp"],
        "runtime_version": _BACKEND_RUNTIME_VERSION,
        "python_version": platform.python_version(),
        "llama_runtime_version": llama_runtime_version,
        "rpc_protocol": expected_rpc_protocol,
        "expected_rpc_protocol": expected_rpc_protocol,
        "release_metadata_path": metadata["release_metadata_path"],
        "release_metadata_source": metadata["release_metadata_source"],
    }


def local_pc_worker_status(
    tailscale_online: bool,
    endpoint: str,
    endpoint_reachable: bool,
    discovered_worker: bool,
) -> dict:
    online = bool(tailscale_online)
    worker = "up" if endpoint_reachable or discovered_worker else "down"
    diagnostic = None
    if worker == "down":
        detail = f"Local RPC endpoint {endpoint} is not responding."
        if online:
            detail += " The Tailscale peer is online; this is a separate worker health check."
        diagnostic = {
            "status": "endpoint_unreachable",
            "endpoint": endpoint,
            "detail": detail,
        }
    return {
        "online": online,
        "tailscale_online": online,
        "worker": worker,
        "worker_diagnostic": diagnostic,
    }


def is_mobile_os(os_name: str | None) -> bool:
    return (os_name or "").lower() in MOBILE_OS


def peer_role(name: str, os_name: str) -> str:
    if name in ROLES:
        return ROLES[name]
    if name == PHONE_NAME or is_mobile_os(os_name):
        kind = (os_name or "").lower()
        if kind == "ios":
            label = "iPhone"
        elif kind == "android":
            label = "Android"
        else:
            label = os_name or "Phone"
        return f"{label} · PrivateLM worker"
    return os_name or "tailnet device"


def unit_title(name: str, os_name: str) -> str:
    if name == PC_NAME:
        return "Worker Brigade"
    if name == SERVER_NAME:
        return "Central Plant"
    if name == PHONE_NAME or is_mobile_os(os_name):
        return "Mobile Unit"
    return "Unit"


def phone_gpu_label(os_name: str | None) -> str:
    if (os_name or "").lower() == "ios":
        return "Apple GPU (Metal)"
    if (os_name or "").lower() == "android":
        return "GPU (Vulkan)"
    return "Phone GPU"


def tailscale_peers() -> list[dict]:
    proc = run([str(TAILSCALE), "status"], timeout=8)
    peers = []
    for line in proc.stdout.splitlines():
        match = re.match(r"^(\d+\.\d+\.\d+\.\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(.*)$", line.strip())
        if not match:
            continue
        ip, name, _user, os_name, status = match.groups()
        if name in HIDDEN_PEERS:
            continue
        offline = status.lower().startswith("offline")
        peers.append(
            {
                "ip": ip,
                "name": name,
                "os": os_name,
                "status": status.strip(),
                "online": not offline,
                "role": peer_role(name, os_name),
                "unit_title": unit_title(name, os_name),
            }
        )
    return peers


def configured_lan_peers(*, probe: bool = True) -> list[dict]:
    """Return the stable LAN inventory without making it inference membership.

    Entries use ``name,ip,os`` separated by semicolons.  This is deliberately
    configuration-driven rather than a blind /24 scan: phones can change IPs,
    and probing every address on a home network is both noisy and ambiguous.
    The worker port is sampled so the dashboard can distinguish a known LAN
    device from a device that is currently serving RPC.  Probes run in
    parallel so one filtered/down host does not multiply refresh latency.
    """
    entries: list[tuple[str, str, str, int]] = []
    for raw in (LAN_PEERS or "").split(";"):
        parts = [part.strip() for part in raw.split(",")]
        if len(parts) < 2 or not parts[0] or not parts[1]:
            continue
        name, ip = parts[0], parts[1]
        os_name = parts[2] if len(parts) > 2 and parts[2] else "lan"
        if name == SERVER_NAME or os_name.lower() == "linux":
            port = SERVER_PROBE_PORT
        elif is_mobile_os(os_name):
            port = PHONE_PROBE_PORT
        else:
            port = PC_PROBE_PORT
        entries.append((name, ip, os_name, port))

    def probe_entry(entry: tuple[str, str, str, int]) -> bool:
        if not probe:
            return False
        _name, ip, _os_name, port = entry
        return bool(port_open(ip, port))

    if probe and len(entries) > 1:
        workers = min(8, len(entries))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(probe_entry, entries))
    else:
        results = [probe_entry(entry) for entry in entries]

    peers: list[dict] = []
    for (name, ip, os_name, _port), online in zip(entries, results):
        peers.append(
            {
                "ip": ip,
                "name": name,
                "os": os_name,
                "status": "LAN RPC online" if online else "LAN RPC port unavailable",
                "online": online,
                "lan_online": online,
                "tailscale_online": False,
                "role": peer_role(name, os_name),
                "unit_title": unit_title(name, os_name),
                "transport": "lan",
            }
        )
    return peers


def cluster_peers(*, probe_lan: bool = True) -> list[dict]:
    """Merge Tailscale and configured LAN identity without duplicating rows."""
    merged: dict[str, dict] = {}
    for peer in tailscale_peers():
        row = dict(peer)
        row["tailscale_online"] = bool(peer.get("online"))
        row["lan_online"] = False
        row["transport"] = "tailscale"
        merged[row["name"]] = row
    for lan in configured_lan_peers(probe=probe_lan):
        row = merged.get(lan["name"])
        if row is None:
            merged[lan["name"]] = dict(lan)
            continue
        row["lan_ip"] = lan["ip"]
        row["lan_online"] = bool(lan.get("lan_online"))
        # In LAN mode use the LAN address as the operational identity. Keep
        # the Tailscale address for diagnostics and rollback visibility.
        row["tailscale_ip"] = row.get("ip")
        if TRANSPORT_MODE in {"lan", "auto"}:
            row["ip"] = lan["ip"]
            row["online"] = bool(lan.get("lan_online"))
            row["status"] = lan["status"]
            row["transport"] = "lan"
    return list(merged.values())


def server_stats() -> dict:
    remote = (
        "nproc; "
        "awk '/MemTotal/{t=$2} /MemAvailable/{a=$2} END{print t, a}' /proc/meminfo; "
        "df -B1 / | awk 'NR==2{print $2,$4}'; "
        "ss -ltn | awk '/:50052|:50053|:11434/{print $4}'; "
        "echo __NVIDIA__; "
        "nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits || true"
    )
    # The dashboard is server-centric on Linux.  When no explicit SSH host is
    # configured, collect the coordinator host's own facts locally instead of
    # invoking ``ssh`` with an empty destination (which produces the misleading
    # ``Could not resolve hostname`` footer error).  Windows keeps the explicit
    # SSH path because its dashboard may be observing a separate Linux host.
    commands: list[list[str]] = []
    # The Linux dashboard is the control plane and therefore already has a
    # trustworthy local view of its own memory, disk, listeners, and GPUs.
    # Probe it first so a stale Tailscale SSH_HOST cannot add an 8-second
    # connection timeout to every refresh after LAN migration. SSH remains a
    # compatibility fallback for unusual installations where the local probe
    # is unavailable.
    if os.name != "nt":
        commands.append(["sh", "-c", remote])
    if SSH_HOST:
        commands.append(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=8",
                SSH_HOST,
                remote,
            ]
        )
    if not commands:
        return {"ok": False, "error": "SSH host is not configured"}

    proc = None
    errors: list[str] = []
    for command in commands:
        try:
            candidate = run(command, timeout=25)
        except (subprocess.TimeoutExpired, OSError) as exc:
            errors.append(str(exc))
            continue
        if candidate.returncode == 0:
            proc = candidate
            break
        errors.append((candidate.stderr or candidate.stdout or "probe failed").strip())
    if proc is None:
        return {"ok": False, "error": "; ".join(error for error in errors if error) or "memory probe failed"}
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    nvidia_at = lines.index("__NVIDIA__") if "__NVIDIA__" in lines else len(lines)
    head = lines[:nvidia_at]
    cores = int(head[0]) if head else 0
    mem = head[1].split() if len(head) > 1 else ["0", "0"]
    disk = head[2].split() if len(head) > 2 else ["0", "0"]
    listeners = head[3:]
    gpus = []
    for line in lines[nvidia_at + 1 :]:
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3 or not parts[1].isdigit():
            continue
        gpus.append(
            {
                "name": parts[0],
                "total": int(parts[1]) * 1024 * 1024,
                "free": int(parts[2]) * 1024 * 1024,
            }
        )
    return {
        "ok": True,
        "cores": cores,
        "total": int(mem[0]) * 1024,
        "free": int(mem[1]) * 1024,
        "disk_total": int(disk[0]),
        "disk_free": int(disk[1]),
        "listeners": listeners,
        "gpus": gpus,
    }


def configured_rpc_endpoints() -> list[str]:
    mode = TRANSPORT_MODE
    selected = RPC_ENDPOINTS
    if mode == "lan" and LAN_RPC_ENDPOINTS:
        selected = LAN_RPC_ENDPOINTS
    elif mode == "tailscale" and TAILSCALE_RPC_ENDPOINTS:
        selected = TAILSCALE_RPC_ENDPOINTS
    elif mode == "auto" and LAN_RPC_ENDPOINTS:
        selected = LAN_RPC_ENDPOINTS
    return [part.strip() for part in selected.split(",") if part.strip()]


def endpoint_host_port(endpoint: str) -> tuple[str, int] | None:
    host, sep, port = endpoint.rpartition(":")
    if not sep or not port.isdigit():
        return None
    return host, int(port)


def known_worker_hosts() -> set[str]:
    hosts = set(SERVER_HOSTS)
    for value in (SERVER_PROBE_HOST, PHONE_PROBE_HOST):
        if value:
            hosts.add(value)
    for endpoint in configured_rpc_endpoints() + [PC_ENDPOINT, PHONE_ENDPOINT, SERVER_ENDPOINT]:
        parsed = endpoint_host_port(endpoint)
        if parsed:
            hosts.add(parsed[0])
    hosts.discard("")
    return hosts


def worker_ports() -> list[int]:
    ports = {50052, 50053, PC_PROBE_PORT, PHONE_PROBE_PORT, SERVER_PROBE_PORT}
    for endpoint in configured_rpc_endpoints():
        parsed = endpoint_host_port(endpoint)
        if parsed:
            ports.add(parsed[1])
    return sorted(port for port in ports if port > 0)


def _expected_worker_ports(peer: dict) -> list[int]:
    """Return the expected worker port(s) for one peer instead of a full scan.

    Core roles have deterministic ports (Windows/PC 50052, Linux/server 50053,
    mobile 50052); configured endpoints can override them. Unknown peers fall
    back to a single default port so discovery stays bounded O(peers).
    """
    ports: list[int] = []

    def add(raw: object) -> None:
        try:
            port = int(raw)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return
        if 0 < port <= 65535 and port not in ports:
            ports.append(port)

    name = str(peer.get("name") or "")
    os_name = str(peer.get("os") or "").strip().lower()
    peer_hosts = {
        str(value or "").strip().strip("[]").lower()
        for value in (peer.get("ip"), peer.get("lan_ip"), peer.get("tailscale_ip"))
        if str(value or "").strip()
    }

    if peer.get("probe_port") is not None:
        add(peer.get("probe_port"))

    named_endpoint = LAYER_ENDPOINTS.get(name) if name else None
    if named_endpoint:
        parsed = endpoint_host_port(str(named_endpoint))
        if parsed:
            add(parsed[1])

    for configured in configured_rpc_endpoints():
        parsed = endpoint_host_port(configured)
        if not parsed:
            continue
        host, port = parsed
        host_norm = host.strip("[]").lower()
        if host_norm in peer_hosts:
            add(port)
        elif name and str(named_endpoint or "") == configured:
            add(port)
        elif (
            name
            and SERVER_NAME
            and name == SERVER_NAME
            and os.name != "nt"
            and host_norm in {"127.0.0.1", "localhost", "::1"}
        ):
            add(port)

    if os_name in MOBILE_OS or (PHONE_NAME and name == PHONE_NAME):
        add(PHONE_PROBE_PORT)
        if PHONE_ENDPOINT:
            parsed = endpoint_host_port(PHONE_ENDPOINT)
            if parsed:
                add(parsed[1])
    elif (SERVER_NAME and name == SERVER_NAME) or os_name == "linux":
        add(SERVER_PROBE_PORT)
        if SERVER_ENDPOINT:
            parsed = endpoint_host_port(SERVER_ENDPOINT)
            if parsed:
                add(parsed[1])
    elif (PC_NAME and name == PC_NAME) or os_name == "windows":
        add(PC_PROBE_PORT)
        if PC_ENDPOINT:
            parsed = endpoint_host_port(PC_ENDPOINT)
            if parsed:
                add(parsed[1])

    if not ports:
        add(PC_PROBE_PORT)
    return ports


def _qualified_mobile_endpoints() -> set[str]:
    """Endpoints of mobile workers with explicit qualified membership evidence."""
    qualified: set[str] = set()
    failures = _rpc_probe_failures_snapshot()
    for row in worker_states.snapshot():
        endpoint = str(row.get("endpoint") or "").strip()
        if not endpoint:
            continue
        state = str(row.get("state") or "")
        if not (
            worker_states.is_inference_member(state)
            or worker_states.is_serving(state)
        ):
            continue
        if _normalized_endpoint(endpoint) in {
            _normalized_endpoint(str(ep)) for ep in failures
        }:
            continue
        qualified.add(endpoint)
    return qualified


def rpc_targets(*, scope: str = "all") -> str:
    """Endpoints for llama-cli --rpc: currently live workers only."""
    if scope == "core":
        return get_core_profile().rpc_csv()
    if scope == SERVER_ONLY_PROFILE_NAME:
        return get_server_only_profile().rpc_csv()
    with _lock:
        live = list(_cache.get("live") or [])
        saved = _cache.get("endpoints") or ""
    if live:
        qualified_mobile = (
            {
                _normalized_endpoint(ep)
                for ep in _qualified_mobile_endpoints()
            }
            if scope in {"all", COLLECTIVE_PROFILE_NAME}
            else set()
        )
        selected: list[str] = []
        for row in live:
            endpoint = str(row.get("endpoint") or "")
            if not endpoint:
                continue
            if not row.get("mobile"):
                selected.append(endpoint)
                continue
            # Candidate PrivateLM ports are never sent to --list-devices.  In
            # the Collective profile only explicitly qualified phone workers
            # enter the RPC target list.
            if _normalized_endpoint(endpoint) in qualified_mobile:
                selected.append(endpoint)
        return ",".join(selected)
    return saved


def launch_rpc_targets(*, scope: str = "all") -> str:
    """RPC targets permitted for a concrete model launch.

    Discovery may still probe qualified phones so they remain visible as
    candidates/standby, but concrete launches exclude every mobile/phone
    endpoint unless the explicit mobile RPC placement gate is enabled.
    """
    targets = rpc_targets(scope=scope)
    if mobile_rpc_policy.mobile_rpc_enabled() or not targets:
        return targets
    if scope in {"core", SERVER_ONLY_PROFILE_NAME}:
        return targets
    qualified_mobile = {
        _normalized_endpoint(ep) for ep in _qualified_mobile_endpoints()
    }
    mobile_hosts: set[str] = set()
    for value in (PHONE_HOST, PHONE_PROBE_HOST):
        host = str(value or "").strip().strip("[]").lower()
        if host:
            mobile_hosts.add(host)
    if PHONE_ENDPOINT:
        parsed = endpoint_host_port(str(PHONE_ENDPOINT))
        if parsed:
            mobile_hosts.add(parsed[0].strip("[]").lower())
    with _lock:
        live_rows = [dict(row) for row in (_cache.get("live") or []) if isinstance(row, Mapping)]
        cached_state = _cache.get("state")
    if isinstance(cached_state, Mapping):
        mobile_hosts |= {
            str(host).strip().strip("[]").lower()
            for host in _state_phone_hosts(cached_state)
            if str(host).strip()
        }
    live_mobile_endpoints: set[str] = set()
    for row in live_rows:
        if not (
            row.get("mobile")
            or row.get("phone")
            or is_mobile_os(row.get("os") or row.get("platform"))
        ):
            continue
        endpoint = str(row.get("endpoint") or "")
        if endpoint:
            live_mobile_endpoints.add(_normalized_endpoint(endpoint))
            parsed = endpoint_host_port(endpoint)
            if parsed:
                mobile_hosts.add(parsed[0].strip("[]").lower())
    kept: list[str] = []
    for raw_target in [part.strip() for part in targets.split(",") if part.strip()]:
        normalized = _normalized_endpoint(raw_target)
        parsed = endpoint_host_port(raw_target)
        host = (parsed[0] if parsed else "").strip("[]").lower()
        if normalized in qualified_mobile or normalized in live_mobile_endpoints:
            continue
        if host and host in mobile_hosts:
            continue
        kept.append(raw_target)
    if not kept:
        disabled_code, disabled_reason = mobile_rpc_policy.mobile_placement_disabled_reason()
        raise RuntimeError(
            f"{disabled_reason or mobile_rpc_policy.MOBILE_RPC_DISABLED_REASON} "
            f"({disabled_code or mobile_rpc_policy.MOBILE_RPC_DISABLED_CODE}): no non-mobile "
            "RPC launch targets remain."
        )
    return ",".join(kept)


def local_llama_cli() -> Path | None:
    """Windows llama-cli used when the Ubuntu SSH host is offline."""
    candidates = []
    if LOCAL_LLAMA_CLI:
        candidates.append(Path(LOCAL_LLAMA_CLI))
    home = Path.home()
    candidates.extend(
        [
            home / "llama-b13501-win-cuda" / "llama-cli.exe",
            home / "llama-b11200-win" / "llama-cli.exe",
            home / "llama-b11200-win-vulkan" / "llama-cli.exe",
            home / "llama-b11200-win-cuda" / "llama-cli.exe",
            Path(r"D:\Thesis project\tools\llama-cpp-cuda124\llama-cli.exe"),
        ]
    )
    for path in candidates:
        if path.is_file():
            return path
    return None


def parse_rpc_devices(text: str) -> list[dict]:
    devices = []
    for line in text.splitlines():
        match = re.search(
            r"(RPC\d+):\s+(\S+)\s+\((\d+)\s+MiB,\s+(\d+)\s+MiB free\)",
            line,
        )
        if match:
            device_id = match.group(1)
            endpoint = match.group(2)
            devices.append(
                {
                    "id": device_id,
                    "probe_id": device_id,
                    "runtime_device_id": device_id,
                    "device_key": f"{endpoint}|{device_id}",
                    "endpoint": endpoint,
                    "total_mib": int(match.group(3)),
                    "free_mib": int(match.group(4)),
                }
            )
    return devices


def _probe_worker(item: tuple[dict, str, int]) -> dict | None:
    peer, host, port = item
    if not port_open(host, port, timeout=1.2):
        return None
    # Use the same transport address that was probed. The Linux dashboard's
    # own worker stays on loopback, while all LAN peers retain their LAN IP.
    # This keeps discovery, RPC telemetry and coordinator membership aligned.
    if peer["name"] == SERVER_NAME and host in {"127.0.0.1", "localhost"}:
        endpoint = SERVER_ENDPOINT or f"127.0.0.1:{port}"
    elif peer["name"] == PC_NAME and host in {"127.0.0.1", "localhost"} and os.name == "nt":
        endpoint = f"127.0.0.1:{port}"
    else:
        endpoint = f"{peer['ip']}:{port}"
    return {
        "name": peer["name"],
        "ip": peer["ip"],
        "os": peer.get("os") or "",
        "port": port,
        "endpoint": endpoint,
        "mobile": is_mobile_os(peer.get("os")) or peer["name"] == PHONE_NAME,
    }


def _core_probe_peers() -> list[dict]:
    """Build probe rows from the named core profile without scanning mobiles."""
    profile = get_core_profile()
    rows: list[dict] = []
    for index, endpoint in enumerate(profile.endpoints):
        parsed = endpoint_host_port(endpoint)
        if parsed is None:
            continue
        host, port = parsed
        member = profile.members[index] if index < len(profile.members) else "core"
        if member == "pc":
            name, os_name = PC_NAME or "pc", "windows"
        elif member == "cluster-server":
            name, os_name = SERVER_NAME or "cluster-server", "linux"
        else:
            name, os_name = member, "core"
        rows.append(
            {
                "name": name,
                "ip": host,
                "os": os_name,
                "online": True,
                "probe_host": host,
                "probe_port": port,
            }
        )
    return rows


def discover_live_workers(force: bool = False, *, scope: str = "all") -> list[dict]:
    """Probe every online Tailscale peer for PrivateLM / ggml-rpc ports."""
    now = time.time()
    with _lock:
        cached = list(_cache.get("live") or [])
        if scope != "core" and not force and cached and now - float(_cache.get("live_at") or 0) < LIVE_WORKER_TTL:
            return cached

    peers = _core_probe_peers() if scope == "core" else cluster_peers()
    probes: list[tuple[dict, str, int]] = []
    for peer in peers:
        if not peer.get("online"):
            continue
        if scope == "core":
            probes.append(
                (
                    peer,
                    peer.get("probe_host") or peer["ip"],
                    int(peer.get("probe_port") or 0),
                )
            )
        else:
            host = (
                "127.0.0.1"
                if SERVER_NAME and peer["name"] == SERVER_NAME and os.name != "nt"
                else peer["ip"]
            )
            for port in _expected_worker_ports(peer):
                probes.append((peer, host, port))

    added: list[dict] = []
    if probes:
        workers = min(12, len(probes))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for row in pool.map(_probe_worker, probes):
                if row:
                    added.append(row)

    # One endpoint per ip:port; prefer the first hit.
    seen: set[str] = set()
    unique: list[dict] = []
    for row in added:
        if row["endpoint"] in seen:
            continue
        seen.add(row["endpoint"])
        unique.append(row)

    phone_hosts = {
        row["ip"]
        for row in unique
        if row.get("mobile") or is_mobile_os(row.get("os"))
    }
    if PHONE_PROBE_HOST:
        phone_hosts.add(PHONE_PROBE_HOST)
    if PHONE_HOST:
        phone_hosts.add(PHONE_HOST)

    if scope == "core":
        return unique

    with _lock:
        _cache["live"] = unique
        _cache["live_at"] = now
        _cache["extra"] = [
            row for row in unique if row["name"] not in {PC_NAME, SERVER_NAME}
        ]
        _cache["scanned_ips"] = [peer["ip"] for peer in peers if peer.get("online")]
        _cache["endpoints"] = merge_rpc_endpoints(unique)
        _cache["phone_hosts"] = phone_hosts
    return unique


def discover_extra_workers() -> dict:
    """Online Tailscale machines beyond the configured PC/server, with open ports."""
    peers = cluster_peers()
    known_names = {name for name in (PC_NAME, SERVER_NAME) if name}
    live = discover_live_workers(force=True)
    others = [
        peer
        for peer in peers
        if peer.get("online") and peer["name"] not in known_names
    ]
    added = [row for row in live if row["name"] not in known_names]
    return {"others": others, "added": added}


def merge_rpc_endpoints(added: list[dict]) -> str:
    """Active RPC target list from workers that answered a port probe.

    Dead hosts from .env must not be mixed in: llama-cli --list-devices
    aborts when any endpoint in --rpc is unreachable.
    """
    seen: set[str] = set()
    ordered = []
    for row in added:
        endpoint = row.get("endpoint") or ""
        if not endpoint or endpoint in seen:
            continue
        seen.add(endpoint)
        ordered.append(endpoint)
    return ",".join(ordered)


def scan_message(others: list[dict], added: list[dict], devices: list[dict]) -> str:
    if not others:
        return "No other machines are online on the tailnet."
    if not added:
        names = ", ".join(peer["name"] for peer in others)
        return (
            f"Besides the known machines, the tailnet has {names}. "
            "None are listening on a worker port."
        )
    answered = {device["endpoint"] for device in devices}
    ready = [row for row in added if row["endpoint"] in answered]
    found = ", ".join(f"{row['name']} port {row['port']}" for row in added)
    if ready:
        return f"Added {found}. Layer shares were recalculated from the devices that answered."
    return (
        f"Found a worker port on {found}, but the server did not return their memory, "
        "so the shares stay on the last successful reading."
    )


def _normalized_endpoint(endpoint: str) -> str:
    parsed = endpoint_host_port(str(endpoint or "").strip())
    if not parsed:
        return str(endpoint or "").strip().lower()
    host, port = parsed
    host = host.strip("[]").lower()
    if host == "localhost":
        host = "127.0.0.1"
    return f"{host}:{port}"


def _iso_timestamp(value: object) -> str | None:
    """Normalize an observed timestamp without inventing missing values."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        stamp = float(value)
        if stamp <= 0 or stamp != stamp or stamp in (float("inf"), float("-inf")):
            return None
        try:
            return datetime.fromtimestamp(stamp, timezone.utc).isoformat()
        except (OverflowError, OSError, ValueError):
            return None
    text = str(value).strip()
    return text or None


_PLACEMENT_OBSERVED_KEYS = (
    "observed_at",
    "verified_at",
    "placement_verified_at",
    "updated_at",
    "created_at",
    "captured_at",
    "timestamp",
)


def _first_timestamp(mapping: object, keys: tuple[str, ...]) -> str | None:
    if not isinstance(mapping, Mapping):
        return None
    for key in keys:
        value = _iso_timestamp(mapping.get(key))
        if value:
            return value
    return None


_OPERATIONAL_PLACEMENT_VERIFICATIONS = frozenset(
    {"runtime_verified", "runtime_memory_observed", "runtime_device_observed"}
)


def _verified_placement_context(llama: dict | None) -> dict:
    """Extract the single authoritative active-placement device view.

    Active inference state is authoritative over secondary discovery probes
    when runtime device identity is observed. Full layer-placement
    verification remains separately reported in ``verification``. Missing
    fields stay missing (None) so callers never fabricate measurements or
    freshness timestamps.
    """
    context: dict = {
        "active": False,
        "running": False,
        "ready": False,
        "healthy": False,
        "verification": "unavailable",
        "source": None,
        "observed_at": None,
        "endpoints": [],
        "raw_endpoints": [],
        "devices_by_endpoint": {},
        "device_rows": [],
        "membership": None,
    }
    if not isinstance(llama, dict):
        return context
    running = bool(llama.get("running"))
    ready = bool(llama.get("ready"))
    healthy_value = llama.get("healthy")
    healthy = healthy_value is not False
    verification = str(llama.get("placement_verification") or "").strip().lower() or "unavailable"
    placement = llama.get("placement") if isinstance(llama.get("placement"), dict) else {}
    actual = llama.get("actual_allocation")
    if not isinstance(actual, dict):
        actual = llama.get("actual") if isinstance(llama.get("actual"), dict) else {}
    membership = llama.get("membership") if isinstance(llama.get("membership"), dict) else None

    predicted = placement.get("predicted_devices") or placement.get("devices") or []
    if not predicted and isinstance(llama.get("predicted"), dict):
        predicted = llama["predicted"].get("devices") or []

    raw_endpoints: list[str] = []
    normalized_endpoints: list[str] = []
    device_rows: list[tuple[str, dict]] = []
    devices_by_endpoint: dict[str, list[dict]] = {}
    for raw in predicted:
        if not isinstance(raw, dict):
            continue
        endpoint = str(raw.get("endpoint") or "").strip()
        if not endpoint:
            continue
        normalized = _normalized_endpoint(endpoint)
        row = dict(raw)
        row["endpoint"] = endpoint
        device_rows.append((normalized, row))
        devices_by_endpoint.setdefault(normalized, []).append(row)
        if endpoint not in raw_endpoints:
            raw_endpoints.append(endpoint)
        if normalized not in normalized_endpoints:
            normalized_endpoints.append(normalized)

    verified_flag = (
        running
        and ready
        and healthy
        and verification in _OPERATIONAL_PLACEMENT_VERIFICATIONS
        and llama.get("placement_match") is not False
        and not actual.get("mapping_error")
    )
    if verified_flag and not raw_endpoints and membership:
        for raw in membership.get("endpoints") or []:
            endpoint = str(raw or "").strip()
            if not endpoint:
                continue
            normalized = _normalized_endpoint(endpoint)
            if endpoint not in raw_endpoints:
                raw_endpoints.append(endpoint)
            if normalized not in normalized_endpoints:
                normalized_endpoints.append(normalized)

    observed_at = (
        _first_timestamp(placement, _PLACEMENT_OBSERVED_KEYS)
        or _first_timestamp(actual, _PLACEMENT_OBSERVED_KEYS)
        or _first_timestamp(membership, _PLACEMENT_OBSERVED_KEYS)
        or _first_timestamp(llama, _PLACEMENT_OBSERVED_KEYS + ("placement_observed_at",))
    )
    source = (
        str(actual.get("source") or "").strip()
        or str(placement.get("source") or "").strip()
        or ("runtime_verified" if verification == "runtime_verified" else None)
        or None
    )
    context.update(
        {
            "active": bool(verified_flag and normalized_endpoints),
            "running": running,
            "ready": ready,
            "healthy": healthy,
            "verification": verification,
            "source": source,
            "observed_at": observed_at,
            "endpoints": normalized_endpoints,
            "raw_endpoints": raw_endpoints,
            "devices_by_endpoint": devices_by_endpoint,
            "device_rows": device_rows,
            "membership": membership,
        }
    )
    return context


def _placement_observation_rows(context: dict) -> list[dict]:
    """Clone verified placement device observations with explicit provenance."""
    rows: list[dict] = []
    for normalized, raw in context.get("device_rows") or []:
        row = dict(raw)
        row["endpoint"] = str(row.get("endpoint") or normalized)
        row["observation_source"] = "verified_placement"
        row["provenance"] = "verified_placement"
        row["memory_source"] = "verified_placement"
        row["active_placement"] = True
        row["observed_at"] = context.get("observed_at")
        rows.append(row)
    return rows


def _device_persistent_keys(row: Mapping | dict) -> set[str]:
    """Persistent backend identity fields for one device row."""
    if not isinstance(row, Mapping):
        return set()
    keys: set[str] = set()
    for field in ("device_key", "persistent_device_key", "backend_id"):
        raw = str(row.get(field) or "").strip()
        if raw:
            keys.add(raw)
    return keys


def _device_fallback_identity_keys(row: Mapping | dict) -> set[str]:
    """Fallback endpoint-scoped keys for rows without persistent identity."""
    if not isinstance(row, Mapping):
        return set()
    endpoint = _normalized_endpoint(str(row.get("endpoint") or ""))
    if not endpoint:
        return set()
    keys: set[str] = set()
    for field in (
        "probe_id",
        "id",
        "runtime_device_id",
        "local_device_id",
        "device_id",
    ):
        raw = str(row.get(field) or "").strip()
        if raw:
            keys.add(f"id:{endpoint}|{raw}")
    kind = str(
        row.get("kind") or row.get("device_kind") or row.get("backend_kind") or ""
    ).strip().lower()
    if kind:
        corrected = _correct_pool_kind(endpoint, kind) or kind
        total = row.get("total_mib")
        if total is None:
            total = row.get("total")
            if isinstance(total, (int, float)) and not isinstance(total, bool):
                total = float(total) / (1024.0 * 1024.0)
        try:
            total_value = int(float(total)) if total is not None else None
        except (TypeError, ValueError):
            total_value = None
        keys.add(f"shape:{endpoint}|{corrected}")
        if total_value is not None:
            keys.add(f"shape:{endpoint}|{corrected}|{total_value}")
    return keys


def _device_identity_keys(row: Mapping | dict) -> set[str]:
    """All identity aliases for a row (persistent preferred, fallback scoped)."""
    keys = {f"persistent:{value}" for value in _device_persistent_keys(row)}
    keys.update(_device_fallback_identity_keys(row))
    return keys


def _device_rows_match(left: Mapping | dict, right: Mapping | dict) -> bool:
    """Match two device rows without conflating re-numbered runtime RPC ids.

    When both rows carry persistent identity, only the persistent keys may
    match.  Endpoint-scoped runtime ids/shape are used only as a fallback when
    at least one row lacks persistent identity (legacy probe fixtures).
    """
    left_persistent = _device_persistent_keys(left)
    right_persistent = _device_persistent_keys(right)
    if left_persistent and right_persistent:
        return bool(left_persistent & right_persistent)
    return bool(
        _device_fallback_identity_keys(left) & _device_fallback_identity_keys(right)
    )


def _device_matches_any(row: Mapping | dict, candidates: list[dict] | tuple[dict, ...]) -> bool:
    for candidate in candidates or []:
        if _device_rows_match(row, candidate):
            return True
    return False


def _active_selected_device_rows(context: Mapping | None) -> list[dict]:
    """Selected device rows from the verified active placement context."""
    if not isinstance(context, Mapping):
        return []
    out: list[dict] = []
    for entry in context.get("device_rows") or []:
        if isinstance(entry, (list, tuple)) and len(entry) == 2:
            raw = entry[1]
        else:
            raw = entry
        if isinstance(raw, Mapping):
            out.append(dict(raw))
    return out


def _device_selection_fields(selected: bool, active: bool) -> dict:
    """Explicit selected/serving vs standby/not-selected status fields."""
    selected = bool(selected)
    if active:
        return {
            "selected": selected,
            "active_placement": selected,
            "serving": selected,
            "standby": not selected,
            "not_selected": not selected,
            "selection_state": "selected" if selected else "not_selected",
        }
    return {
        "selected": False,
        "active_placement": False,
        "serving": False,
        "standby": False,
        "not_selected": False,
        "selection_state": "",
    }


def _annotate_device_selection_flags(
    rows: list[dict],
    *,
    selected_rows: list[dict] | None = None,
    active: bool = False,
) -> list[dict]:
    """Attach consistent selected/serving/standby status to device rows."""
    candidates = list(selected_rows or [])
    for row in rows:
        if not isinstance(row, dict):
            continue
        match = None
        if active:
            for candidate in candidates:
                if _device_rows_match(row, candidate):
                    match = candidate
                    break
        selected = bool(active and match is not None)
        row.update(_device_selection_fields(selected, active))
        if active and selected:
            if match is not None:
                planned = match.get("planned_layers", match.get("layers"))
                if planned is not None:
                    row["planned_layers"] = planned
                if match.get("layers") is not None:
                    row["layers"] = match.get("layers")
                if match.get("layer_range") is not None:
                    row["layer_range"] = match.get("layer_range")
                row["actual_layers"] = match.get("actual_layers")
            else:
                row["actual_layers"] = None
            if row.get("planned_layers") is None:
                row["planned_layers"] = row.get("layers")
            row["excluded"] = False
            row["exclusion_code"] = ""
            row["exclusion_reason"] = ""
        elif active and not selected:
            row["planned_layers"] = 0
            row["layers"] = 0
            row["actual_layers"] = None
            row["layer_range"] = None
            row["excluded"] = True
            row["exclusion_code"] = "not_selected"
            row["exclusion_reason"] = "Not selected in active placement"
    return rows


def _merge_endpoint_inventory_rows(
    active_rows: list[dict],
    cached_rows: list[dict],
    *,
    selected_rows: list[dict] | None = None,
) -> list[dict]:
    """Merge current endpoint rows with cached sibling inventory.

    Current selected/authoritative rows win by persistent identity.  Cached
    rows for unselected siblings are carried forward with their original
    provenance/observed_at values instead of inventing fresh measurements.
    """
    active = [dict(row) for row in active_rows or [] if isinstance(row, dict)]
    cached = [dict(row) for row in cached_rows or [] if isinstance(row, dict)]
    if not cached:
        return active
    selected = list(selected_rows or [])
    matched_active: set[int] = set()
    merged: list[dict] = []
    for prior in cached:
        match_index = None
        for index, candidate in enumerate(active):
            if index in matched_active:
                continue
            if _device_rows_match(prior, candidate):
                match_index = index
                break
        if match_index is not None:
            matched_active.add(match_index)
            act = active[match_index]
            if selected and _device_matches_any(act, selected):
                row = dict(act)
            else:
                # Preserve the last known hardware observation/provenance for
                # an unselected sibling; fill only missing metadata.
                row = dict(prior)
                for key, value in act.items():
                    if row.get(key) is None and value is not None:
                        row[key] = value
        else:
            row = dict(prior)
            if not row.get("observation_source"):
                row["observation_source"] = "rpc_cache"
            if not row.get("provenance"):
                row["provenance"] = row["observation_source"]
        if any(_device_rows_match(row, existing) for existing in merged):
            continue
        merged.append(row)
    for index, act in enumerate(active):
        if index in matched_active:
            continue
        row = dict(act)
        if any(_device_rows_match(row, existing) for existing in merged):
            continue
        merged.append(row)
    return merged


def parse_rpc_probe_failure(
    text: str,
    expected_protocol: str | None = None,
) -> dict | None:
    """Parse protocol/handshake failure evidence from RPC probe output."""
    return _device_policy.parse_rpc_protocol_mismatch(text, expected_protocol)


def _record_rpc_probe_failure(targets: str, text: str) -> None:
    """Remember structured probe failure details without inventing versions."""
    endpoints = [part.strip() for part in str(targets or "").split(",") if part.strip()]
    if not endpoints:
        return
    parsed = parse_rpc_probe_failure(text)
    if parsed is None:
        compact = " ".join(str(text or "").split())
        if not compact:
            return
        parsed = {
            "code": "rpc_handshake_failed",
            "reason": f"RPC handshake failed: {compact[:240]}",
            "detail": compact[:240],
            "worker_protocol": None,
            "expected_protocol": _device_policy.DEFAULT_EXPECTED_RPC_PROTOCOL,
            "compatible": False,
            "mismatch": False,
            "status": "failed",
        }
    observed_at = time.time()
    parsed = {
        **dict(parsed),
        "observed_at": observed_at,
        "observed_at_iso": _iso_timestamp(observed_at),
        "source": "probe_output",
    }
    with _lock:
        failures = _cache.setdefault("rpc_probe_failures", {})
        if not isinstance(failures, dict):
            failures = {}
            _cache["rpc_probe_failures"] = failures
        for endpoint in endpoints:
            failures[_normalized_endpoint(endpoint)] = dict(parsed)


def _clear_rpc_probe_failures(endpoints: list[str]) -> None:
    with _lock:
        failures = _cache.get("rpc_probe_failures")
        if not isinstance(failures, dict):
            return
        for endpoint in endpoints:
            failures.pop(_normalized_endpoint(endpoint), None)


RPC_PROBE_FAILURE_TTL_S = 90.0
PROTOCOL_SOURCE_PRIORITY = {
    "mdns": 4,
    "worker_registry": 3,
    "registry": 3,
    "probe_output": 2,
    "rpc_probe": 2,
    "qualification": 1,
    "state": 1,
    "protocol": 1,
    "cache": 0,
}


def _epoch_from_timestamp(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        if not (number > 0 and number == number and abs(number) != float("inf")):
            return None
        return number
    text = str(value).strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    except (ValueError, TypeError):
        return None


def _rpc_probe_failure_fresh(failure: Mapping | None, now: float | None = None) -> bool:
    if not isinstance(failure, Mapping):
        return False
    current = time.time() if now is None else float(now)
    observed = _epoch_from_timestamp(failure.get("observed_at"))
    if observed is None:
        # Legacy cached probe failures have no observation time: treat as stale
        # evidence only, never as a current mismatch.
        return False
    if observed > current + 30.0:
        return False
    return (current - observed) <= RPC_PROBE_FAILURE_TTL_S


def _rpc_probe_failures_snapshot(*, include_stale: bool = False, now: float | None = None) -> dict[str, dict]:
    current = time.time() if now is None else float(now)
    expired: list[str] = []
    with _lock:
        raw = _cache.get("rpc_probe_failures")
        if not isinstance(raw, dict):
            return {}
        snapshot: dict[str, dict] = {}
        for key, value in raw.items():
            if not isinstance(value, dict):
                continue
            norm = _normalized_endpoint(str(key))
            fresh = _rpc_probe_failure_fresh(value, current)
            if not fresh and not include_stale:
                expired.append(str(key))
                continue
            row = dict(value)
            if not fresh:
                row["fresh"] = False
                row["stale"] = True
            snapshot[norm] = row
    if expired:
        with _lock:
            raw = _cache.get("rpc_probe_failures")
            if isinstance(raw, dict):
                for key in expired:
                    raw.pop(key, None)
    return snapshot


def _make_protocol_candidate(
    source: str,
    detected: object = None,
    *,
    compatible: object = None,
    mismatch: object = None,
    status: object = None,
    reason: object = "",
    detail: object = "",
    code: object = "",
    observed_at: object = None,
    fresh: bool = True,
    required: object = None,
) -> dict | None:
    normalized_detected = _mobile_qualification_protocol_value(detected)
    normalized_required = _mobile_qualification_protocol_value(required)
    status_text = str(status or "").strip().lower()
    has_result = (
        normalized_detected is not None
        or mismatch is True
        or compatible is False
        or compatible is True
        or status_text in {"compatible", "mismatch", "failed", "incompatible"}
    )
    if not has_result:
        return None
    return {
        "source": source,
        "detected": normalized_detected,
        "required": normalized_required,
        "compatible": compatible,
        "mismatch": mismatch,
        "status": status_text or None,
        "reason": str(reason or ""),
        "detail": str(detail or ""),
        "code": str(code or ""),
        "observed_at": observed_at,
        "fresh": bool(fresh),
    }


def _mdns_protocol_candidate(row: Mapping | None, *, now: float | None = None) -> dict | None:
    if not isinstance(row, Mapping):
        return None
    current = time.time() if now is None else float(now)
    detected = _device_policy.extract_worker_rpc_protocol(row)
    if detected is None and isinstance(row.get("txt"), Mapping):
        detected = _device_policy.extract_worker_rpc_protocol(row.get("txt"))
    fresh = True
    observed_raw = row.get("last_seen") or row.get("observed_at")
    observed_epoch = _epoch_from_timestamp(observed_raw)
    if row.get("stale") is True:
        fresh = False
    if observed_epoch is not None:
        age = current - observed_epoch
        if age > MDNS_STALE_AFTER or age < -30.0:
            fresh = False
    age_value = row.get("age_s")
    if isinstance(age_value, (int, float)) and not isinstance(age_value, bool):
        if float(age_value) > MDNS_STALE_AFTER:
            fresh = False
    if detected is None:
        return None
    return _make_protocol_candidate(
        "mdns",
        detected,
        observed_at=observed_epoch if observed_epoch is not None else observed_raw,
        fresh=fresh,
        detail=str(row.get("engine") or row.get("runtime_version") or ""),
    )


def _registry_protocol_candidate(row: Mapping | None, *, now: float | None = None) -> dict | None:
    if not isinstance(row, Mapping):
        return None
    current = time.time() if now is None else float(now)
    detected = _device_policy.extract_worker_rpc_protocol(row)
    if detected is None and isinstance(row.get("metrics"), Mapping):
        detected = _mobile_qualification_protocol_value(row["metrics"].get("rpc_protocol"))
    if detected is None and isinstance(row.get("capabilities"), Mapping):
        detected = _device_policy.extract_worker_rpc_protocol(row.get("capabilities"))
    if detected is None:
        return None
    fresh = True
    if row.get("stale") is True or row.get("metrics_stale") is True:
        fresh = False
    if row.get("token_expired") is True:
        fresh = False
    if str(row.get("agent_state") or "").strip().lower() in {"offline", "stale", "expired"}:
        fresh = False
    observed_raw = (
        row.get("observed_at")
        or row.get("last_heartbeat_at")
        or row.get("metrics_received_at")
        or row.get("metrics_observed_at")
        or row.get("registered_at")
    )
    observed_epoch = _epoch_from_timestamp(observed_raw)
    ttl = 30.0
    try:
        ttl = float(getattr(WORKER_REGISTRY, "heartbeat_ttl_s", 30.0) or 30.0)
    except Exception:  # noqa: BLE001
        ttl = 30.0
    if observed_epoch is not None:
        age = current - observed_epoch
        if age > max(ttl, 30.0) * 2.0 or age < -30.0:
            fresh = False
    return _make_protocol_candidate(
        "worker_registry",
        detected,
        observed_at=observed_epoch if observed_epoch is not None else observed_raw,
        fresh=fresh,
        detail=str(row.get("runtime_version") or ""),
    )


def _probe_failure_protocol_candidate(failure: Mapping | None, *, now: float | None = None) -> dict | None:
    if not isinstance(failure, Mapping):
        return None
    current = time.time() if now is None else float(now)
    detected = (
        failure.get("detected_protocol")
        or failure.get("worker_protocol")
        or failure.get("detected")
    )
    fresh = _rpc_probe_failure_fresh(failure, current)
    observed = _epoch_from_timestamp(failure.get("observed_at"))
    return _make_protocol_candidate(
        "probe_output",
        detected,
        compatible=failure.get("compatible"),
        mismatch=failure.get("mismatch"),
        status=failure.get("status") or ("mismatch" if failure.get("mismatch") else "failed"),
        reason=failure.get("reason") or "",
        detail=failure.get("detail") or "",
        code=failure.get("code") or "",
        observed_at=observed if observed is not None else failure.get("observed_at"),
        fresh=fresh,
        required=failure.get("expected_protocol") or failure.get("required_protocol"),
    )


def _protocol_candidate_from_mapping(
    mapping: Mapping | None,
    *,
    default_source: str = "state",
    now: float | None = None,
    fresh: bool | None = None,
) -> dict | None:
    if not isinstance(mapping, Mapping):
        return None
    current = time.time() if now is None else float(now)
    source = str(
        mapping.get("protocol_source")
        or mapping.get("source")
        or mapping.get("_protocol_source")
        or default_source
    ).strip() or default_source
    if source in {"mdns_stale", "cache", "probe_cache"}:
        source = "probe_output" if source == "probe_cache" else source
    detected = (
        mapping.get("detected")
        or mapping.get("worker_protocol")
        or mapping.get("detected_protocol")
        or mapping.get("rpc_protocol")
    )
    required = mapping.get("required") or mapping.get("expected_protocol") or mapping.get("required_protocol")
    is_fresh = mapping.get("fresh", mapping.get("protocol_fresh"))
    if fresh is not None:
        is_fresh = fresh
    if is_fresh is None:
        is_fresh = not bool(mapping.get("stale") or mapping.get("protocol_stale"))
    observed_raw = (
        mapping.get("observed_at")
        or mapping.get("protocol_observed_at")
        or mapping.get("last_seen")
    )
    observed_epoch = _epoch_from_timestamp(observed_raw)
    if source == "mdns" and is_fresh:
        age_value = mapping.get("age_s")
        if isinstance(age_value, (int, float)) and not isinstance(age_value, bool) and float(age_value) > MDNS_STALE_AFTER:
            is_fresh = False
        if observed_epoch is not None:
            age = current - observed_epoch
            if age > MDNS_STALE_AFTER:
                is_fresh = False
    return _make_protocol_candidate(
        source,
        detected,
        compatible=mapping.get("compatible", mapping.get("rpc_compatible")),
        mismatch=mapping.get("mismatch", mapping.get("protocol_mismatch")),
        status=mapping.get("status") or mapping.get("protocol_status"),
        reason=mapping.get("reason") or mapping.get("protocol_reason") or "",
        detail=mapping.get("detail") or mapping.get("protocol_detail") or "",
        code=mapping.get("code") or "",
        observed_at=observed_epoch if observed_epoch is not None else observed_raw,
        fresh=bool(is_fresh),
        required=required,
    )


def _resolve_protocol_evidence(
    candidates: list[Mapping | None],
    *,
    expected_protocol: object | None = None,
    now: float | None = None,
) -> dict:
    """Resolve protocol evidence using authoritative source priority.

    Priority: fresh mDNS > fresh authenticated worker registry/telemetry >
    fresh direct RPC probe output > qualification/state fallback.  Stale
    cache/probe evidence is never promoted to a current mismatch.
    """
    current = time.time() if now is None else float(now)
    required = (
        _mobile_qualification_protocol_value(expected_protocol)
        or getattr(_device_policy, "DEFAULT_EXPECTED_RPC_PROTOCOL", "12.0.0")
    )
    prepared: list[dict] = []
    for raw in candidates:
        if not isinstance(raw, Mapping):
            continue
        candidate = dict(raw)
        source = str(candidate.get("source") or "state").strip().lower()
        if source in {"registry", "worker_registry"}:
            source = "worker_registry"
        elif source in {"rpc_probe", "probe", "probe_failure"}:
            source = "probe_output"
        candidate["source"] = source
        candidate["priority"] = PROTOCOL_SOURCE_PRIORITY.get(source, 0)
        observed_epoch = _epoch_from_timestamp(candidate.get("observed_at"))
        candidate["_observed_epoch"] = observed_epoch or 0.0
        if candidate.get("detected") is not None:
            candidate["detected"] = _mobile_qualification_protocol_value(candidate.get("detected"))
        prepared.append(candidate)

    fresh_candidates = [row for row in prepared if row.get("fresh") is True]
    stale_candidates = [row for row in prepared if row.get("fresh") is not True]
    pool = fresh_candidates or stale_candidates
    if not pool:
        return {
            "detected": None,
            "required": required,
            "worker_protocol": None,
            "expected_protocol": required,
            "compatible": None,
            "mismatch": False,
            "status": "unknown",
            "detail": "RPC protocol metadata is unavailable",
            "reason": "",
            "code": "",
            "protocol_source": None,
            "source": None,
            "protocol_fresh": False,
            "fresh": False,
            "stale": False,
            "protocol_observed_at": None,
            "observed_at": None,
            "age_s": None,
        }
    chosen = max(
        pool,
        key=lambda row: (int(row.get("priority") or 0), float(row.get("_observed_epoch") or 0.0)),
    )
    is_fresh = chosen.get("fresh") is True
    source = str(chosen.get("source") or "state")
    observed_epoch = _epoch_from_timestamp(chosen.get("observed_at"))
    observed_iso = _iso_timestamp(observed_epoch) if observed_epoch is not None else (
        _iso_timestamp(chosen.get("observed_at")) if isinstance(chosen.get("observed_at"), (int, float)) else (str(chosen.get("observed_at")) if chosen.get("observed_at") else None)
    )
    age_s = round(max(0.0, current - observed_epoch), 1) if observed_epoch is not None else None
    if not is_fresh:
        return {
            "detected": None,
            "required": required,
            "worker_protocol": None,
            "expected_protocol": required,
            "compatible": None,
            "mismatch": False,
            "status": "unknown",
            "detail": "Stale RPC protocol evidence ignored",
            "reason": "",
            "code": "",
            "protocol_source": source,
            "source": source,
            "protocol_fresh": False,
            "fresh": False,
            "stale": True,
            "protocol_observed_at": observed_iso,
            "observed_at": observed_iso,
            "age_s": age_s,
            "stale_evidence": {
                "source": source,
                "detected": chosen.get("detected"),
                "status": chosen.get("status"),
                "mismatch": bool(chosen.get("mismatch")),
                "observed_at": observed_iso,
                "age_s": age_s,
            },
        }

    detected = _mobile_qualification_protocol_value(chosen.get("detected"))
    status_explicit = str(chosen.get("status") or "").strip().lower()
    explicit_mismatch = bool(
        chosen.get("mismatch") is True
        or chosen.get("compatible") is False
        or status_explicit in {"mismatch", "incompatible", "failed", "handshake_failed"}
    )
    explicit_compatible = bool(
        chosen.get("compatible") is True
        or status_explicit == "compatible"
    )
    if detected is not None:
        compatible = bool(_device_policy.rpc_protocol_compatible(detected, required))
        if explicit_mismatch or not compatible:
            reason = str(chosen.get("reason") or "").strip()
            if not reason or "detected" not in reason.lower():
                parsed = _device_policy.parse_rpc_protocol_mismatch(
                    f"RPC server version mismatch: {detected}",
                    expected_protocol=required,
                )
                reason = str((parsed or {}).get("reason") or "RPC protocol mismatch")
            parsed = _device_policy.parse_rpc_protocol_mismatch(
                f"RPC server version mismatch: {detected}",
                expected_protocol=required,
            )
            detail = str(chosen.get("detail") or "").strip()
            if not detail or detail == reason:
                detail = str((parsed or {}).get("detail") or reason)
            result_status = "mismatch"
            result = {
                "detected": detected,
                "required": required,
                "worker_protocol": detected,
                "expected_protocol": required,
                "compatible": False,
                "mismatch": True,
                "status": result_status,
                "detail": detail,
                "reason": reason,
                "code": "rpc_protocol_mismatch",
            }
        else:
            result = {
                "detected": detected,
                "required": required,
                "worker_protocol": detected,
                "expected_protocol": required,
                "compatible": True,
                "mismatch": False,
                "status": "compatible",
                "detail": f"RPC {detected} compatible with RPC {required}",
                "reason": "",
                "code": "",
            }
    elif explicit_compatible and not explicit_mismatch:
        result = {
            "detected": None,
            "required": required,
            "worker_protocol": None,
            "expected_protocol": required,
            "compatible": True,
            "mismatch": False,
            "status": "compatible",
            "detail": str(chosen.get("detail") or "RPC protocol compatible (explicit evidence)"),
            "reason": "",
            "code": "",
        }
    elif explicit_mismatch:
        reason = str(chosen.get("reason") or chosen.get("detail") or "RPC protocol incompatible")
        result = {
            "detected": None,
            "required": required,
            "worker_protocol": None,
            "expected_protocol": required,
            "compatible": False,
            "mismatch": True,
            "status": "mismatch",
            "detail": str(chosen.get("detail") or reason),
            "reason": reason,
            "code": str(chosen.get("code") or "rpc_protocol_mismatch"),
        }
    else:
        result = {
            "detected": None,
            "required": required,
            "worker_protocol": None,
            "expected_protocol": required,
            "compatible": None,
            "mismatch": False,
            "status": "unknown",
            "detail": str(chosen.get("detail") or "RPC protocol metadata is unavailable"),
            "reason": "",
            "code": "",
        }
    result.update(
        {
            "protocol_source": source,
            "source": source,
            "protocol_fresh": True,
            "fresh": True,
            "stale": False,
            "protocol_observed_at": observed_iso,
            "observed_at": observed_iso,
            "age_s": age_s,
        }
    )
    return result


def _apply_resolved_protocol(target: dict, resolved: Mapping, *, apply_stale: bool = False) -> None:
    """Publish resolved protocol fields consistently on a machine/worker row."""
    if not isinstance(target, dict) or not isinstance(resolved, Mapping):
        return
    protocol = dict(resolved)
    target["protocol"] = protocol
    target["protocol_source"] = protocol.get("protocol_source")
    target["protocol_fresh"] = bool(protocol.get("fresh"))
    target["protocol_observed_at"] = protocol.get("protocol_observed_at")
    target["protocol_stale"] = bool(protocol.get("stale"))
    target["protocol_status"] = protocol.get("status") or "unknown"
    detected = protocol.get("detected")
    required = protocol.get("required")
    if detected is not None:
        target["rpc_protocol"] = detected
        target["detected_protocol"] = detected
    else:
        # Do not leave a superseded cached RPC7 value on a fresh compatible or
        # stale-evidence row.
        target["rpc_protocol"] = None
        target["detected_protocol"] = None
    if required is not None:
        target["expected_protocol"] = required
        target["required_protocol"] = required
    target["rpc_compatible"] = protocol.get("compatible")
    target["protocol_mismatch"] = bool(protocol.get("mismatch"))
    target["rpc_protocol_mismatch"] = bool(protocol.get("mismatch"))
    target["protocol_reason"] = protocol.get("reason") or ""
    target["protocol_detail"] = protocol.get("detail") or ""
    if protocol.get("fresh") and protocol.get("compatible") is True and protocol.get("mismatch") is False:
        target["protocol_status"] = "compatible"
        target["rpc_compatible"] = True
        target["protocol_mismatch"] = False
        target["rpc_protocol_mismatch"] = False
        if str(target.get("protocol_reason") or "").strip():
            target["protocol_reason"] = ""
    if protocol.get("status") == "mismatch":
        target["protocol_mismatch"] = True
        target["rpc_protocol_mismatch"] = True
        target["rpc_compatible"] = False
        target["protocol_status"] = "mismatch"
    if not protocol.get("fresh"):
        target.pop("rpc_compatible", None)


def _clear_superseded_probe_failure(endpoint: object, resolved: Mapping | None) -> bool:
    if not isinstance(resolved, Mapping):
        return False
    key = _normalized_endpoint(str(endpoint or ""))
    if not key:
        return False
    source = str(resolved.get("protocol_source") or "")
    if not (
        resolved.get("fresh") is True
        and resolved.get("compatible") is True
        and resolved.get("mismatch") is False
        and source in {"mdns", "worker_registry", "probe_output"}
    ):
        return False
    failures = _rpc_probe_failures_snapshot(include_stale=True)
    if key not in failures:
        return False
    if source == "probe_output":
        # A fresh successful probe output supersedes an older cached failure.
        pass
    _clear_rpc_probe_failures([key])
    return True


def _protocol_candidates_for_endpoint(
    endpoint: object,
    *,
    mdns_rows: list[Mapping] | None = None,
    registry_rows: list[Mapping] | None = None,
    failure: Mapping | None = None,
    qualification: Mapping | None = None,
    extra: list[Mapping | None] | None = None,
    expected_protocol: object | None = None,
    now: float | None = None,
) -> dict:
    current = time.time() if now is None else float(now)
    endpoint_text = str(endpoint or "").strip()
    norm = _normalized_endpoint(endpoint_text)
    host = ""
    parsed = endpoint_host_port(endpoint_text)
    if parsed:
        host = parsed[0].strip("[]").lower()
    candidates: list[Mapping | None] = []
    for row in mdns_rows or []:
        if not isinstance(row, Mapping):
            continue
        row_ip = str(row.get("ip") or "").strip().strip("[]").lower()
        row_port = row.get("port")
        matches = False
        if parsed and row_ip == host:
            if row_port in (None, "") or str(row_port) == str(parsed[1]):
                matches = True
        if not matches:
            continue
        candidates.append(_mdns_protocol_candidate(row, now=current))
    for row in registry_rows or []:
        if not isinstance(row, Mapping):
            continue
        endpoints = row.get("endpoints") if isinstance(row.get("endpoints"), Mapping) else {}
        values = [
            endpoints.get("rpc"),
            endpoints.get("lan"),
            endpoints.get("tailscale"),
            row.get("endpoint"),
        ]
        normalized_values = {
            _normalized_endpoint(str(value or "")) for value in values if str(value or "").strip()
        }
        registry_host = str(row.get("device_id") or row.get("name") or "").strip().lower()
        if norm in normalized_values or (host and registry_host == host):
            candidates.append(_registry_protocol_candidate(row, now=current))
    if failure is not None:
        candidates.append(_probe_failure_protocol_candidate(failure, now=current))
    if isinstance(qualification, Mapping):
        qual_protocol = (
            qualification.get("protocol")
            if isinstance(qualification.get("protocol"), Mapping)
            else qualification
        )
        candidates.append(
            _protocol_candidate_from_mapping(
                qual_protocol,
                default_source="qualification",
                now=current,
                fresh=bool(qualification.get("fresh", True)),
            )
        )
    for item in extra or []:
        candidates.append(item)
    resolved = _resolve_protocol_evidence(
        candidates,
        expected_protocol=expected_protocol,
        now=current,
    )
    # Clear cached mismatches superseded by fresh compatible evidence.
    if endpoint_text:
        _clear_superseded_probe_failure(endpoint_text, resolved)
    return resolved


class MobileQualificationError(ValueError):
    """Structured failure for the explicit operator qualification route."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 422,
        code: str = "qualification_failed",
        details: Mapping | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.code = str(code)
        self.details = dict(details or {})


_MOBILE_ENDPOINT_HOST_RE = re.compile(r"^[A-Za-z0-9._:\[\]-]+$")
_MOBILE_QUALIFICATION_PROBE_TIMEOUT = 15.0


def _parse_mobile_qualification_endpoint(endpoint: object) -> tuple[str, str, str, int]:
    """Validate endpoint shape and return (raw, normalized, host, port)."""
    if not isinstance(endpoint, str):
        raise MobileQualificationError(
            "endpoint must be a host:port string",
            status_code=400,
            code="invalid_endpoint",
        )
    raw = endpoint.strip()
    if not raw or len(raw) > 255 or any(ch.isspace() for ch in raw):
        raise MobileQualificationError(
            "endpoint must be a valid host:port string",
            status_code=400,
            code="invalid_endpoint",
        )
    host, sep, port_text = raw.rpartition(":")
    if (
        not sep
        or not port_text.isdigit()
        or not host
        or not _MOBILE_ENDPOINT_HOST_RE.match(host)
        or (host.startswith("[") != host.endswith("]"))
        or host.strip("[]").startswith("-")
    ):
        raise MobileQualificationError(
            "endpoint must be a valid host:port string",
            status_code=400,
            code="invalid_endpoint",
        )
    port = int(port_text)
    if port <= 0 or port > 65535:
        raise MobileQualificationError(
            "endpoint port must be between 1 and 65535",
            status_code=400,
            code="invalid_endpoint",
        )
    host_clean = host.strip("[]").lower()
    normalized = _normalized_endpoint(raw)
    if not normalized:
        raise MobileQualificationError(
            "endpoint must be a valid host:port string",
            status_code=400,
            code="invalid_endpoint",
        )
    return raw, normalized, host_clean, port


def _mobile_qualification_platform(value: object) -> str | None:
    text = str(value or "").strip().lower()
    if not text:
        return None
    if text in {"android", "ios", "iphone", "ipad", "ipados"}:
        return text
    if "iphone" in text or "ipad" in text or "ios" in text:
        return "ios"
    if "android" in text:
        return "android"
    return None


def _mobile_qualification_protocol_value(value: object) -> str | None:
    normalized = _device_policy.normalize_rpc_protocol(value)
    return normalized


def _mobile_protocol_from_row(row: Mapping | None) -> str | None:
    if not isinstance(row, Mapping):
        return None
    protocol = row.get("protocol")
    if isinstance(protocol, Mapping):
        for key in ("detected", "worker_protocol", "protocol"):
            value = _mobile_qualification_protocol_value(protocol.get(key))
            if value:
                return value
    for key in ("rpc_protocol", "detected_protocol", "worker_protocol"):
        value = _mobile_qualification_protocol_value(row.get(key))
        if value:
            return value
    extracted = _device_policy.extract_worker_rpc_protocol(row)
    return _mobile_qualification_protocol_value(extracted)


def _mobile_endpoint_context(raw: str, normalized: str, host: str, port: int) -> dict:
    """Collect known-mobile evidence and metadata for one validated endpoint."""
    context: dict = {
        "known": False,
        "sources": [],
        "name": None,
        "platform": None,
        "mdns": None,
        "live": None,
        "registry": None,
        "persisted": None,
        "metadata_rows": [],
        "non_phone": [],
        "protocol_candidates": [],
    }

    def mark_known(source: str) -> None:
        context["known"] = True
        if source not in context["sources"]:
            context["sources"].append(source)

    def remember_name(value: object) -> None:
        text = str(value or "").strip()
        if text and not context["name"]:
            context["name"] = text

    def remember_platform(value: object) -> None:
        platform_name = _mobile_qualification_platform(value)
        if platform_name and not context["platform"]:
            context["platform"] = platform_name

    def remember_protocol(source: str, value: object) -> None:
        detected = _mobile_qualification_protocol_value(value)
        if detected:
            context["protocol_candidates"].append((source, detected))

    # Configured phone identity.
    if host and host in {
        str(PHONE_HOST or "").strip().strip("[]").lower(),
        str(PHONE_PROBE_HOST or "").strip().strip("[]").lower(),
    }:
        mark_known("configured_phone")
    if PHONE_ENDPOINT and _normalized_endpoint(PHONE_ENDPOINT) == normalized:
        mark_known("configured_phone_endpoint")

    # Cached discovery phone hosts and live worker inventory.
    with _lock:
        cached_phone_hosts = {
            str(value or "").strip().strip("[]").lower()
            for value in (_cache.get("phone_hosts") or set())
            if str(value or "").strip()
        }
        cached_live = [
            dict(row) for row in (_cache.get("live") or []) if isinstance(row, Mapping)
        ]
        cached_state = (
            dict(_cache.get("state"))
            if isinstance(_cache.get("state"), Mapping)
            else None
        )
    if host and host in cached_phone_hosts:
        mark_known("phone_hosts")

    for row in cached_live:
        endpoint_value = str(row.get("endpoint") or "").strip()
        if not endpoint_value or _normalized_endpoint(endpoint_value) != normalized:
            continue
        row_mobile = bool(
            row.get("mobile")
            or row.get("phone")
            or is_mobile_os(row.get("os") or row.get("platform"))
            or (PHONE_NAME and row.get("name") == PHONE_NAME)
        )
        if row_mobile:
            mark_known("live")
            context["live"] = dict(row)
            context["metadata_rows"].append(("live", row))
            remember_name(row.get("name"))
            remember_platform(row.get("os") or row.get("platform"))
            remember_protocol("live", _mobile_protocol_from_row(row))
        else:
            context["non_phone"].append("live")

    # Fresh/cached mDNS advertisements.
    try:
        mdns_rows = mdns_services()
    except Exception:  # noqa: BLE001 - discovery must not break validation
        mdns_rows = []
    for row in mdns_rows or []:
        if not isinstance(row, Mapping):
            continue
        row_ip = str(row.get("ip") or "").strip().strip("[]").lower()
        if not row_ip or row_ip != host:
            continue
        raw_port = row.get("port")
        try:
            row_port = int(raw_port) if raw_port not in (None, "") else None
        except (TypeError, ValueError):
            row_port = None
        if row_port is not None and row_port != port:
            continue
        mark_known("mdns")
        context["mdns"] = dict(row)
        context["metadata_rows"].append(("mdns", row))
        remember_name(row.get("name") or row.get("model") or row.get("service_name"))
        model_text = " ".join(
            str(row.get(key) or "")
            for key in ("name", "model", "service_name", "host")
        ).lower()
        if "ipad" in model_text or "iphone" in model_text or "ios" in model_text:
            remember_platform("ios")
        remember_protocol("mdns", _mobile_protocol_from_row(row))
        break
    if context["mdns"] is not None:
        mark_known("mdns")

    # Cached dashboard state (machines, RPC rows, workers, phone_hosts).
    if isinstance(cached_state, Mapping):
        for value in cached_state.get("phone_hosts") or []:
            if str(value or "").strip().strip("[]").lower() == host:
                mark_known("state_phone_hosts")
                break
        for machine in cached_state.get("machines") or []:
            if not isinstance(machine, Mapping):
                continue
            machine_hosts = {
                str(machine.get(key) or "").strip().strip("[]").lower()
                for key in ("ip", "host", "lan_ip", "tailscale_ip")
                if str(machine.get(key) or "").strip()
            }
            machine_endpoint = str(machine.get("endpoint") or "").strip()
            endpoint_matches_machine = bool(
                machine_endpoint and _normalized_endpoint(machine_endpoint) == normalized
            )
            if host not in machine_hosts and not endpoint_matches_machine:
                continue
            machine_mobile = bool(
                machine.get("mobile")
                or is_mobile_os(machine.get("os") or machine.get("platform"))
            )
            if machine_mobile:
                mark_known("machine_state")
                context["metadata_rows"].append(("machine", machine))
                remember_name(machine.get("name"))
                remember_platform(machine.get("os") or machine.get("platform"))
                remember_protocol("machine", _mobile_protocol_from_row(machine))
            else:
                context["non_phone"].append("machine_state")
        for key in ("rpc", "workers_status"):
            for row in cached_state.get(key) or []:
                if not isinstance(row, Mapping):
                    continue
                if _normalized_endpoint(str(row.get("endpoint") or "")) != normalized:
                    continue
                row_mobile = bool(
                    row.get("mobile")
                    or row.get("phone")
                    or str(row.get("kind") or "").strip().lower()
                    in {"phone", "unified"}
                    or is_mobile_os(row.get("os") or row.get("platform"))
                )
                if row_mobile:
                    mark_known("state_rpc")
                    context["metadata_rows"].append(("state_rpc", row))
                    remember_protocol("state_rpc", _mobile_protocol_from_row(row))
                    lifecycle = row.get("lifecycle") if isinstance(row.get("lifecycle"), Mapping) else {}
                    if lifecycle:
                        remember_protocol(
                            "state_rpc_lifecycle",
                            (lifecycle.get("protocol") or {}).get("detected")
                            if isinstance(lifecycle.get("protocol"), Mapping)
                            else None,
                        )
                else:
                    context["non_phone"].append("state_rpc")

    # Worker qualification ladder metadata (mobile & protocol evidence).
    for row in worker_states.snapshot():
        if not isinstance(row, Mapping):
            continue
        if _normalized_endpoint(str(row.get("endpoint") or "")) != normalized:
            continue
        row_mobile = bool(
            row.get("mobile") is True
            or is_mobile_os(row.get("platform"))
            or str(row.get("platform") or "").strip().lower()
            in {"android", "ios", "iphone", "ipad", "ipados"}
        )
        if row_mobile:
            mark_known("worker_states")
            context["metadata_rows"].append(("worker_states", row))
            remember_name(row.get("name"))
            remember_platform(row.get("platform"))
            qualification = (
                row.get("qualification")
                if isinstance(row.get("qualification"), Mapping)
                else {}
            )
            proto_meta = (
                qualification.get("protocol")
                if isinstance(qualification.get("protocol"), Mapping)
                else {}
            )
            remember_protocol(
                "worker_states",
                proto_meta.get("detected") or proto_meta.get("worker_protocol"),
            )

    # Worker registry is supplementary but can confirm mobile identity/protocol.
    try:
        registry_rows = _registry_rows()
    except Exception:  # noqa: BLE001
        registry_rows = []
    for row in registry_rows or []:
        if not isinstance(row, Mapping):
            continue
        endpoints = row.get("endpoints") if isinstance(row.get("endpoints"), Mapping) else {}
        values = [
            endpoints.get("rpc"),
            endpoints.get("lan"),
            endpoints.get("tailscale"),
            row.get("endpoint"),
        ]
        if normalized not in {
            _normalized_endpoint(str(value or ""))
            for value in values
            if str(value or "").strip()
        }:
            continue
        row_mobile = bool(
            row.get("mobile")
            or row.get("phone")
            or is_mobile_os(row.get("platform") or row.get("os"))
            or str(row.get("kind") or "").strip().lower() in {"phone", "unified"}
        )
        context["registry"] = dict(row)
        context["metadata_rows"].append(("registry", row))
        remember_protocol("registry", _mobile_protocol_from_row(row))
        if row_mobile:
            mark_known("registry")
            remember_name(row.get("name"))
            remember_platform(row.get("platform") or row.get("os"))
        break

    # Persisted operator qualification records also identify known phones
    # (needed to requalify a previously qualified device that is currently
    # offline).
    persisted = mobile_qualification.get_qualification(normalized)
    if isinstance(persisted, Mapping):
        context["persisted"] = dict(persisted)
        context["metadata_rows"].append(("persisted", persisted))
        if persisted.get("mobile") is not False:
            mark_known("persisted_qualification")
            remember_name(persisted.get("name"))
            remember_platform(persisted.get("platform"))
            proto = (
                persisted.get("protocol")
                if isinstance(persisted.get("protocol"), Mapping)
                else {}
            )
            remember_protocol(
                "persisted",
                proto.get("detected")
                or persisted.get("detected_protocol")
                or persisted.get("rpc_protocol"),
            )

    context["known"] = bool(context["sources"])
    return context


def _extract_probe_success_protocol(text: str) -> str | None:
    """Parse an explicitly reported successful RPC protocol version, if any."""
    if not text:
        return None
    patterns = (
        r"rpc\s+(?:server\s+)?version\s*[:=]\s*v?(?:rpc)?(\d+(?:\.\d+){0,2})",
        r"rpc\s+protocol(?:\s+version)?\s*[:=]\s*v?(?:rpc)?(\d+(?:\.\d+){0,2})",
        r"(?:worker\s+)?rpc\s+protocol\s*(?:is|:|=)\s*v?(?:rpc)?(\d+(?:\.\d+){0,2})",
        r"protocol\s+version\s*[:=]\s*v?(\d+(?:\.\d+){0,2})",
    )
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if not match:
            continue
        value = _mobile_qualification_protocol_value(match.group(1))
        if value:
            return value
    return None


def _probe_mobile_endpoint_solo(endpoint: str, *, timeout: float = 15.0) -> dict:
    """Run bounded solo ``llama-cli --rpc endpoint --list-devices --verbose``."""
    local = local_llama_cli()
    attempts: list[dict] = []
    proc = None
    used_handler = None
    combined = ""
    if local is not None:
        args = [str(local), "--rpc", endpoint, "--list-devices", "--verbose"]
        try:
            proc = run(args, timeout=timeout)
            used_handler = "local"
            attempts.append({"handler": "local", "command": " ".join(args)})
        except subprocess.TimeoutExpired:
            attempts.append({"handler": "local", "command": " ".join(args), "timed_out": True})
            raise MobileQualificationError(
                f"RPC probe timed out after {timeout:.0f}s for {endpoint}",
                status_code=422,
                code="rpc_probe_timeout",
                details={"endpoint": endpoint, "timeout_s": timeout, "timed_out": True},
            )
        except OSError as exc:
            attempts.append({"handler": "local", "error": str(exc)})
            proc = None
    if proc is None and SSH_HOST and LLAMA_CLI:
        command = (
            f"{shlex.quote(str(LLAMA_CLI))} --rpc {shlex.quote(endpoint)} "
            "--list-devices --verbose"
        )
        args = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=8",
            SSH_HOST,
            command,
        ]
        try:
            proc = run(args, timeout=timeout)
            used_handler = "ssh"
            attempts.append({"handler": "ssh", "command": command})
        except subprocess.TimeoutExpired:
            attempts.append({"handler": "ssh", "command": command, "timed_out": True})
            raise MobileQualificationError(
                f"RPC probe timed out after {timeout:.0f}s for {endpoint}",
                status_code=422,
                code="rpc_probe_timeout",
                details={"endpoint": endpoint, "timeout_s": timeout, "timed_out": True},
            )
        except OSError as exc:
            attempts.append({"handler": "ssh", "error": str(exc)})
            proc = None
    if proc is None:
        raise MobileQualificationError(
            "No llama-cli executable is configured for the qualification probe",
            status_code=422,
            code="rpc_probe_unavailable",
            details={"endpoint": endpoint, "attempts": attempts},
        )
    stdout = str(getattr(proc, "stdout", "") or "")
    stderr = str(getattr(proc, "stderr", "") or "")
    combined = (stderr + "\n" + stdout).strip()
    return {
        "proc": proc,
        "stdout": stdout,
        "stderr": stderr,
        "combined": combined,
        "handler": used_handler,
        "attempts": attempts,
        "returncode": getattr(proc, "returncode", 0),
    }


def _mobile_qualification_mismatch_failure(
    endpoint: str,
    reason: str,
    *,
    parsed: Mapping | None = None,
    detected: str | None = None,
    required: str | None = None,
    source: str | None = None,
) -> MobileQualificationError:
    required_value = required or _device_policy.DEFAULT_EXPECTED_RPC_PROTOCOL
    detected_value = detected
    parse_reason = reason
    if isinstance(parsed, Mapping):
        detected_value = detected_value or parsed.get("detected_protocol") or parsed.get("worker_protocol")
        required_value = parsed.get("required_protocol") or parsed.get("expected_protocol") or required_value
        parse_reason = str(parsed.get("reason") or reason)
    elif detected_value and required_value:
        synthesized = _device_policy.parse_rpc_protocol_mismatch(
            f"RPC server version mismatch: {detected_value}",
            expected_protocol=required_value,
        )
        if synthesized:
            parse_reason = str(synthesized.get("reason") or parse_reason)
    protocol = {
        "detected": detected_value,
        "required": required_value,
        "worker_protocol": detected_value,
        "expected_protocol": required_value,
        "compatible": False,
        "mismatch": True,
        "status": "mismatch",
        "detail": parse_reason,
        "reason": parse_reason,
        "code": "rpc_protocol_mismatch",
    }
    observed_at = time.time()
    failure = {
        "code": "rpc_protocol_mismatch",
        "reason": parse_reason,
        "detail": str((parsed or {}).get("detail") if isinstance(parsed, Mapping) else parse_reason)
        or parse_reason,
        "worker_protocol": detected_value,
        "expected_protocol": required_value,
        "detected_protocol": detected_value,
        "required_protocol": required_value,
        "compatible": False,
        "mismatch": True,
        "status": "mismatch",
        "observed_at": observed_at,
        "observed_at_iso": _iso_timestamp(observed_at),
        "source": "probe_output",
    }
    with _lock:
        failures = _cache.setdefault("rpc_probe_failures", {})
        if isinstance(failures, dict):
            failures[_normalized_endpoint(endpoint)] = dict(failure)
    return MobileQualificationError(
        parse_reason,
        status_code=422,
        code="rpc_protocol_mismatch",
        details={
            "endpoint": _normalized_endpoint(endpoint),
            "reason": parse_reason,
            "detail": failure.get("detail"),
            "qualified": False,
            "protocol": protocol,
            "protocol_status": "mismatch",
            "detected_protocol": detected_value,
            "required_protocol": required_value,
            "protocol_source": source,
        },
    )


def _gate_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _gate_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not (number > 0 and number == number and abs(number) != float("inf")):
        return None
    return number


def _gate_nonneg_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not (number >= 0 and number == number and abs(number) != float("inf")):
        return None
    return number


def _gate_evidence_timestamp(candidate: Mapping | None, fallback: str) -> str | None:
    if not isinstance(candidate, Mapping):
        return fallback
    for key in ("observed_at", "timestamp", "recorded_at", "measured_at"):
        if key in candidate and candidate.get(key) is not None:
            value = candidate.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                iso = _iso_timestamp(value)
                if iso:
                    return iso
            elif isinstance(value, str) and value.strip():
                return value.strip()
    return fallback


def _qualification_gate_record(
    gate_id: str,
    label: str,
    *,
    status: str,
    passed: bool,
    detail: str,
    evidence: Mapping | None,
    observed_at: str | None,
    evaluated_at: str,
    required: bool = True,
) -> dict:
    not_run = status == "not_run"
    return {
        "id": gate_id,
        "label": label,
        "required": bool(required),
        "passed": bool(passed) if not not_run else False,
        "status": status,
        "detail": detail,
        "evidence": dict(evidence) if isinstance(evidence, Mapping) and not not_run else None,
        "observed_at": None if not_run else observed_at,
        "timestamp": None if not_run else observed_at,
        "evaluated_at": evaluated_at,
    }


def _extract_gate_evidence_sources(evidence: Mapping | None) -> list[Mapping]:
    containers: list[Mapping] = []
    raw = evidence if isinstance(evidence, Mapping) else {}
    for key in ("gate_evidence", "evidence", "operator_evidence"):
        nested = raw.get(key)
        if isinstance(nested, Mapping):
            containers.append(nested)
    containers.append(raw)
    return containers


def _unwrap_gate_evidence(value: Mapping) -> Mapping:
    inner = value.get("evidence")
    if not isinstance(inner, Mapping):
        inner = value.get("data") if isinstance(value.get("data"), Mapping) else None
    if isinstance(inner, Mapping):
        merged = dict(inner)
        merged.update({k: v for k, v in value.items() if k not in {"evidence", "data"}})
        return merged
    return value


def _extract_named_gate(
    containers: list[Mapping],
    keys: tuple[str, ...],
) -> Mapping | None:
    lowered = {key.lower() for key in keys}
    for container in containers:
        for key in keys:
            value = container.get(key)
            if isinstance(value, Mapping):
                return _unwrap_gate_evidence(value)
        gates_box = container.get("gates")
        if isinstance(gates_box, Mapping):
            for key in keys:
                value = gates_box.get(key)
                if isinstance(value, Mapping):
                    return _unwrap_gate_evidence(value)
        elif isinstance(gates_box, list):
            for item in gates_box:
                if not isinstance(item, Mapping):
                    continue
                item_id = str(item.get("id") or item.get("name") or "").strip().lower()
                if item_id in lowered:
                    return _unwrap_gate_evidence(item)
    return None


def _evaluate_canary_gate(containers: list[Mapping], evaluated_at: str) -> dict:
    candidate = _extract_named_gate(
        containers,
        ("small_model_canary", "canary", "canary_evidence"),
    )
    if candidate is None:
        return _qualification_gate_record(
            mobile_qualification.GATE_SMALL_MODEL_CANARY,
            "Small model canary",
            status="not_run",
            passed=False,
            detail="Small model canary evidence was not supplied; fail closed.",
            evidence=None,
            observed_at=None,
            evaluated_at=evaluated_at,
        )
    passed_flag = candidate.get("passed") if "passed" in candidate else candidate.get("ok")
    if passed_flag is None and "success" in candidate:
        passed_flag = candidate.get("success")
    status_claim = str(
        candidate.get("status") or candidate.get("result") or ""
    ).strip().lower()
    explicit_pass = bool(
        passed_flag is True
        or (
            isinstance(passed_flag, str)
            and passed_flag.strip().lower() in {"1", "true", "yes", "passed", "ok", "success"}
        )
        or status_claim in {"passed", "pass", "ok", "success", "succeeded"}
    )
    explicit_fail = bool(
        passed_flag is False
        or (
            isinstance(passed_flag, str)
            and passed_flag.strip().lower() in {"0", "false", "no", "failed", "fail"}
        )
        or status_claim in {"failed", "fail", "error", "not_run"}
    )
    if explicit_fail or not explicit_pass:
        return _qualification_gate_record(
            mobile_qualification.GATE_SMALL_MODEL_CANARY,
            "Small model canary",
            status="failed",
            passed=False,
            detail="Small model canary evidence did not report a successful generation.",
            evidence=dict(candidate),
            observed_at=_gate_evidence_timestamp(candidate, evaluated_at),
            evaluated_at=evaluated_at,
        )
    for key in ("latency_ms", "ttft_ms", "decode_tok_s"):
        if key in candidate and candidate.get(key) is not None:
            if _gate_number(candidate.get(key)) is None:
                return _qualification_gate_record(
                    mobile_qualification.GATE_SMALL_MODEL_CANARY,
                    "Small model canary",
                    status="failed",
                    passed=False,
                    detail=f"Small model canary evidence field {key} is not a positive finite number.",
                    evidence=dict(candidate),
                    observed_at=_gate_evidence_timestamp(candidate, evaluated_at),
                    evaluated_at=evaluated_at,
                )
    evidence = dict(candidate)
    evidence.setdefault("source", "operator_supplied")
    model_text = str(candidate.get("model") or "").strip()
    detail = (
        f"Small model canary passed for {model_text}"
        if model_text
        else "Small model canary evidence explicitly reported success"
    )
    return _qualification_gate_record(
        mobile_qualification.GATE_SMALL_MODEL_CANARY,
        "Small model canary",
        status="passed",
        passed=True,
        detail=detail,
        evidence=evidence,
        observed_at=_gate_evidence_timestamp(candidate, evaluated_at),
        evaluated_at=evaluated_at,
    )


def _evaluate_latency_bandwidth_gate(containers: list[Mapping], evaluated_at: str) -> dict:
    candidate = _extract_named_gate(
        containers,
        ("latency_bandwidth", "latency", "bandwidth", "network_evidence"),
    )
    flat_latency = None
    flat_bandwidth = None
    for container in containers:
        if flat_latency is None and "latency_ms" in container:
            flat_latency = container.get("latency_ms")
        elif flat_latency is None and "rtt_ms" in container:
            flat_latency = container.get("rtt_ms")
        if flat_bandwidth is None and "bandwidth_gbps" in container:
            flat_bandwidth = container.get("bandwidth_gbps")
        elif flat_bandwidth is None and "bandwidth_mbps" in container:
            flat_bandwidth = container.get("bandwidth_mbps")
    if candidate is None and (flat_latency is not None or flat_bandwidth is not None):
        candidate = {}
        if flat_latency is not None:
            candidate["latency_ms"] = flat_latency
        if flat_bandwidth is not None:
            if any("bandwidth_gbps" in c for c in containers):
                candidate["bandwidth_gbps"] = flat_bandwidth
            else:
                candidate["bandwidth_mbps"] = flat_bandwidth
    if candidate is None:
        return _qualification_gate_record(
            mobile_qualification.GATE_LATENCY_BANDWIDTH,
            "Latency and bandwidth evidence",
            status="not_run",
            passed=False,
            detail="Latency/bandwidth measurement evidence was not supplied; fail closed.",
            evidence=None,
            observed_at=None,
            evaluated_at=evaluated_at,
        )
    status_claim = str(candidate.get("status") or "").strip().lower()
    if status_claim in {"failed", "fail", "error", "not_run"}:
        return _qualification_gate_record(
            mobile_qualification.GATE_LATENCY_BANDWIDTH,
            "Latency and bandwidth evidence",
            status="failed",
            passed=False,
            detail="Latency/bandwidth evidence reported failure.",
            evidence=dict(candidate),
            observed_at=_gate_evidence_timestamp(candidate, evaluated_at),
            evaluated_at=evaluated_at,
        )
    latency = None
    for key in ("latency_ms", "rtt_ms", "latency"):
        if key in candidate and candidate.get(key) is not None:
            latency = _gate_number(candidate.get(key))
            if latency is None:
                return _qualification_gate_record(
                    mobile_qualification.GATE_LATENCY_BANDWIDTH,
                    "Latency and bandwidth evidence",
                    status="failed",
                    passed=False,
                    detail=f"Latency field {key} is not a positive finite number.",
                    evidence=dict(candidate),
                    observed_at=_gate_evidence_timestamp(candidate, evaluated_at),
                    evaluated_at=evaluated_at,
                )
            break
    bandwidth = None
    bandwidth_key = None
    for key in ("bandwidth_gbps", "bandwidth_mbps", "bandwidth"):
        if key in candidate and candidate.get(key) is not None:
            bandwidth = _gate_number(candidate.get(key))
            if bandwidth is None:
                return _qualification_gate_record(
                    mobile_qualification.GATE_LATENCY_BANDWIDTH,
                    "Latency and bandwidth evidence",
                    status="failed",
                    passed=False,
                    detail=f"Bandwidth field {key} is not a positive finite number.",
                    evidence=dict(candidate),
                    observed_at=_gate_evidence_timestamp(candidate, evaluated_at),
                    evaluated_at=evaluated_at,
                )
            bandwidth_key = key
            break
    if latency is None or bandwidth is None or bandwidth_key is None:
        return _qualification_gate_record(
            mobile_qualification.GATE_LATENCY_BANDWIDTH,
            "Latency and bandwidth evidence",
            status="failed",
            passed=False,
            detail="Latency/bandwidth evidence must include measured latency_ms and bandwidth_gbps.",
            evidence=dict(candidate),
            observed_at=_gate_evidence_timestamp(candidate, evaluated_at),
            evaluated_at=evaluated_at,
        )
    evidence = dict(candidate)
    evidence["latency_ms"] = latency
    evidence[bandwidth_key] = bandwidth
    evidence.setdefault("source", "operator_supplied")
    return _qualification_gate_record(
        mobile_qualification.GATE_LATENCY_BANDWIDTH,
        "Latency and bandwidth evidence",
        status="passed",
        passed=True,
        detail=f"Measured latency {latency:g} ms and bandwidth {bandwidth:g} ({bandwidth_key})",
        evidence=evidence,
        observed_at=_gate_evidence_timestamp(candidate, evaluated_at),
        evaluated_at=evaluated_at,
    )


def _evaluate_memory_admission_gate(
    *,
    context: Mapping,
    containers: list[Mapping],
    operator_memory: Mapping | None,
    device_memory: Mapping,
    evaluated_at: str,
) -> tuple[dict, dict]:
    supplied: dict[str, float] = {}
    sources: list[Mapping] = []
    for original in [operator_memory or {}, *containers]:
        if not isinstance(original, Mapping):
            continue
        sources.append(original)
        for nested_key in ("memory", "device_memory", "metrics", "resources"):
            nested = original.get(nested_key)
            if isinstance(nested, Mapping):
                sources.append(nested)
    for source in sources:
        for key in (
            "allocatable_mib",
            "memory_total_mib",
            "memory_available_mib",
            "total_mib",
            "free_mib",
        ):
            if key not in source or source.get(key) is None:
                continue
            value = _gate_nonneg_number(source.get(key))
            if value is None:
                gate = _qualification_gate_record(
                    mobile_qualification.GATE_MEMORY_ADMISSION,
                    "Memory admission",
                    status="failed",
                    passed=False,
                    detail=f"Memory field {key} is not a finite non-negative number.",
                    evidence={"field": key, "value": source.get(key)},
                    observed_at=_gate_evidence_timestamp(source, evaluated_at),
                    evaluated_at=evaluated_at,
                )
                return gate, {}
            supplied[key] = value
    total_mib = supplied.get("memory_total_mib", supplied.get("total_mib"))
    if total_mib is None:
        total_mib = _gate_nonneg_number(device_memory.get("total_mib"))
    free_mib = supplied.get("memory_available_mib", supplied.get("free_mib"))
    if free_mib is None:
        free_mib = _gate_nonneg_number(device_memory.get("free_mib"))
    allocatable_mib = supplied.get("allocatable_mib")
    if allocatable_mib is None:
        fresh_mdns = (
            context.get("mdns")
            if isinstance(context.get("mdns"), Mapping)
            and context.get("mdns", {}).get("stale") is not True
            else None
        )
        registry_ctx = context.get("registry")
        fresh_registry = (
            registry_ctx
            if isinstance(registry_ctx, Mapping)
            and registry_ctx.get("stale") is not True
            and registry_ctx.get("metrics_stale") is not True
            else None
        )
        allocatable_mib = mobile_rpc_policy.explicit_allocatable_mib(
            {
                "mdns": fresh_mdns,
                "registry": fresh_registry,
            }
        )
    from layer_split import COMPUTE_BUFFER_MIB, RPC_OVERHEAD_MIB

    safety_reserve_mib = float(_safety_margin_mib("phone"))
    row: dict = {
        "endpoint": context.get("endpoint") or device_memory.get("endpoint"),
        "kind": "phone",
        "platform": context.get("platform") or "android",
        "memory_total_mib": total_mib,
        "memory_available_mib": free_mib,
        "free_mib": free_mib,
        "allocatable_mib": allocatable_mib,
    }
    # Preserve raw telemetry staleness so stale evidence fails closed.
    for nested_key in ("mdns", "registry"):
        if isinstance(context.get(nested_key), Mapping):
            row[nested_key] = dict(context.get(nested_key) or {})
    admission = mobile_rpc_policy.mobile_admission_budget(
        row,
        kv_mib=0.0,
        compute_buffers_mib=0.0,
        rpc_overhead_mib=0.0,
        safety_margin_mib=safety_reserve_mib,
    )
    contract = dict(admission.get("contract") or {})
    basis_mib = float(admission.get("memory_basis_mib") or 0.0)
    basis_source = str(admission.get("memory_basis_source") or "")
    usable_mib = float(admission.get("usable_mib") or 0.0)
    overhead_mib = float(admission.get("mobile_worker_overhead_mib") or 0.0)
    overhead_source = str(admission.get("mobile_worker_overhead_source") or "")
    reserves = dict(admission.get("reserves") or {})
    telemetry_quality = str(admission.get("telemetry_quality") or "")
    evidence = {
        "memory_basis_mib": round(float(basis_mib), 3),
        "memory_basis_source": basis_source,
        "allocatable_mib": allocatable_mib,
        "allocatable_memory": admission.get("allocatable_memory"),
        "memory_total_mib": total_mib,
        "memory_available_mib": free_mib,
        "free_mib": free_mib,
        "physical_memory": admission.get("physical_memory"),
        "system_available_memory": admission.get("system_available_memory"),
        "worker_rss": admission.get("worker_rss"),
        "worker_native_allocations": admission.get("worker_native_allocations"),
        "worker_backend_cache": admission.get("worker_backend_cache"),
        "telemetry_quality": telemetry_quality,
        "telemetry_quality_reason": admission.get("telemetry_quality_reason"),
        "observed_at": admission.get("observed_at"),
        "allocatable_basis": admission.get("allocatable_basis"),
        "mobile_worker_overhead_mib": overhead_mib,
        "peak_worker_overhead_mib": admission.get("peak_worker_overhead_mib"),
        "overhead_margin_mib": admission.get("overhead_margin_mib"),
        "mobile_min_reserve_mib": float(reserves.get("mobile_min_reserve_mib") or 0.0),
        "mobile_worker_overhead_source": overhead_source,
        "overhead_profile_measured": admission.get("profile_measured"),
        "overhead_profile_device_id": admission.get("profile_device_id"),
        "overhead_profile_confidence": admission.get("profile_confidence"),
        "overhead_profile_sample_count": admission.get("profile_sample_count"),
        "safety_reserve_mib": safety_reserve_mib,
        "usable_weight_budget_mib": round(float(usable_mib), 3),
        "reserves": {
            "peak_worker_overhead_mib": float(reserves.get("peak_worker_overhead_mib") or 0.0),
            "overhead_margin_mib": float(reserves.get("overhead_margin_mib") or 0.0),
            "safety_reserve_mib": safety_reserve_mib,
            "kv_reserve_mib": 0.0,
            "compute_buffers_mib": 0.0,
            "rpc_overhead_mib": 0.0,
            "mobile_min_reserve_mib": float(reserves.get("mobile_min_reserve_mib") or 0.0),
            "mobile_worker_overhead_mib": overhead_mib,
        },
        "contract": contract,
        "policy": mobile_rpc_policy.policy_metadata(),
        "source": basis_source,
    }
    exclusion_code = str(admission.get("excluded_code") or "")
    if not exclusion_code and basis_mib > 0 and usable_mib > 0:
        gate = _qualification_gate_record(
            mobile_qualification.GATE_MEMORY_ADMISSION,
            "Memory admission",
            status="passed",
            passed=True,
            detail=(
                f"{basis_mib:.0f} MiB basis ({basis_source}, telemetry {telemetry_quality or 'unknown'}) "
                f"leaves {usable_mib:.0f} MiB after peak mobile overhead "
                f"{float(admission.get('peak_worker_overhead_mib') or 0):.0f} MiB "
                f"+ margin {float(admission.get('overhead_margin_mib') or 0):.0f} MiB, "
                f"min reserve {float(reserves.get('mobile_min_reserve_mib') or 0):.0f} MiB "
                f"and {safety_reserve_mib:.0f} MiB safety reserve"
            ),
            evidence=evidence,
            observed_at=evaluated_at,
            evaluated_at=evaluated_at,
        )
    else:
        gate = _qualification_gate_record(
            mobile_qualification.GATE_MEMORY_ADMISSION,
            "Memory admission",
            status="failed",
            passed=False,
            detail=(
                f"No usable mobile memory after overhead/reserve: "
                f"{admission.get('excluded_reason') or (f'basis {basis_mib:.0f} MiB, overhead {overhead_mib:.0f} MiB, safety reserve {safety_reserve_mib:.0f} MiB')}"
            ),
            evidence=evidence,
            observed_at=evaluated_at,
            evaluated_at=evaluated_at,
        )
    memory = {
        "total_mib": int(total_mib) if total_mib is not None else int(device_memory.get("total_mib") or 0),
        "free_mib": int(free_mib) if free_mib is not None else int(device_memory.get("free_mib") or 0),
        "devices": [dict(row) for row in device_memory.get("devices") or []],
    }
    if allocatable_mib is not None:
        memory["allocatable_mib"] = allocatable_mib
    memory["memory_contract"] = contract
    return gate, memory

def _qualification_gate_breakdown(gates: list[dict]) -> dict:
    return {
        str(row.get("id")): dict(row)
        for row in gates
        if isinstance(row, Mapping) and row.get("id")
    }


def _qualification_failure_payload(
    endpoint: str,
    gates: list[dict],
    *,
    protocol: Mapping | None = None,
    detected_protocol: str | None = None,
    required_protocol: str | None = None,
    extra: Mapping | None = None,
) -> dict:
    failed = [
        row for row in gates
        if isinstance(row, Mapping)
        and row.get("required") is not False
        and row.get("status") == "failed"
    ]
    not_run = [
        row for row in gates
        if isinstance(row, Mapping)
        and row.get("required") is not False
        and row.get("status") == "not_run"
    ]
    payload = {
        "endpoint": endpoint,
        "qualified": False,
        "gates": gates,
        "gate_breakdown": _qualification_gate_breakdown(gates),
        "gates_passed": False,
        "required_gates": list(mobile_qualification.REQUIRED_GATE_IDS),
        "failed_gates": [row.get("id") for row in failed],
        "not_run_gates": [row.get("id") for row in not_run],
        "protocol": dict(protocol) if isinstance(protocol, Mapping) else None,
        "detected_protocol": detected_protocol,
        "required_protocol": required_protocol,
    }
    if isinstance(extra, Mapping):
        payload.update(dict(extra))
    return payload


def qualify_mobile_endpoint(
    endpoint: object,
    *,
    name: str | None = None,
    requalify: bool = False,
    timeout: float = _MOBILE_QUALIFICATION_PROBE_TIMEOUT,
    gate_evidence: Mapping | None = None,
    operator_memory: Mapping | None = None,
    evidence: Mapping | None = None,
) -> dict:
    """Explicitly probe and qualify one known mobile RPC endpoint.

    The operator POST is the qualification gate: it requires a real bounded
    solo ``llama-cli --list-devices --verbose`` answer from the exact endpoint,
    resolved compatible protocol evidence, a passing memory-admission check
    using ``allocatable_mib`` (or measured free memory) minus measured mobile
    overhead/reserve, explicit small-model canary evidence, and explicit
    measured latency/bandwidth evidence.  Missing evidence fails closed and is
    never invented.  Successful records persist structured gates and advance
    the worker ladder to InferenceQualified (never ActiveWorker).
    """
    requalify_flag = (
        requalify
        if isinstance(requalify, bool)
        else _parse_bool_flag(requalify, False)
    )
    evidence_input = gate_evidence if isinstance(gate_evidence, Mapping) else evidence
    raw_endpoint, normalized, host, port = _parse_mobile_qualification_endpoint(endpoint)
    if evidence_input is None or isinstance(evidence_input, Mapping):
        pending = mobile_qualification.get_pending_gate_evidence(normalized)
        if isinstance(pending, Mapping) and pending:
            merged = dict(pending)
            if isinstance(evidence_input, Mapping):
                for key, value in evidence_input.items():
                    if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
                        inner = dict(merged[key])
                        inner.update(dict(value))
                        merged[key] = inner
                    else:
                        merged[key] = value
            evidence_input = merged
    context = _mobile_endpoint_context(raw_endpoint, normalized, host, port)
    if not context.get("known"):
        detail = (
            "endpoint belongs to a known non-mobile worker"
            if context.get("non_phone")
            else "endpoint is not a known mobile/phone worker"
        )
        raise MobileQualificationError(
            f"{detail}: {normalized}",
            status_code=400,
            code="unknown_mobile_endpoint",
            details={
                "endpoint": normalized,
                "known": False,
                "sources": list(context.get("sources") or []),
            },
        )

    existing_worker = worker_states.get_worker(normalized)
    if (
        isinstance(existing_worker, Mapping)
        and str(existing_worker.get("state") or "") == worker_states.QUARANTINED
        and not requalify_flag
    ):
        raise MobileQualificationError(
            "Endpoint is quarantined; pass requalify=true to run explicit requalification.",
            status_code=409,
            code="worker_quarantined",
            details={
                "endpoint": normalized,
                "state": worker_states.QUARANTINED,
                "quarantine_reason": existing_worker.get("quarantine_reason"),
            },
        )

    evaluated_at = _gate_now_iso()
    evidence_containers = _extract_gate_evidence_sources(evidence_input)
    probe = _probe_mobile_endpoint_solo(normalized, timeout=timeout)
    combined = str(probe.get("combined") or "")
    required_protocol = _device_policy.DEFAULT_EXPECTED_RPC_PROTOCOL
    parsed_failure = parse_rpc_probe_failure(combined)
    if parsed_failure is not None and parsed_failure.get("mismatch"):
        _record_rpc_probe_failure(normalized, combined)
        canary_gate = _evaluate_canary_gate(evidence_containers, evaluated_at)
        latency_gate = _evaluate_latency_bandwidth_gate(evidence_containers, evaluated_at)
        protocol_gate = _qualification_gate_record(
            mobile_qualification.GATE_RPC_PROTOCOL,
            "RPC handshake and protocol",
            status="failed",
            passed=False,
            detail=str(parsed_failure.get("reason") or parsed_failure.get("detail") or "RPC protocol mismatch"),
            evidence=dict(parsed_failure),
            observed_at=evaluated_at,
            evaluated_at=evaluated_at,
        )
        gates = [
            _qualification_gate_record(
                mobile_qualification.GATE_DIRECT_LIST_DEVICES,
                "Direct --list-devices",
                status="not_run",
                passed=False,
                detail="Probe failed protocol handshake before device enumeration.",
                evidence=None,
                observed_at=None,
                evaluated_at=evaluated_at,
            ),
            protocol_gate,
            _qualification_gate_record(
                mobile_qualification.GATE_MEMORY_ADMISSION,
                "Memory admission",
                status="not_run",
                passed=False,
                detail="Memory admission was not evaluated after protocol failure.",
                evidence=None,
                observed_at=None,
                evaluated_at=evaluated_at,
            ),
            canary_gate,
            latency_gate,
        ]
        error = _mobile_qualification_mismatch_failure(
            normalized,
            str(parsed_failure.get("reason") or parsed_failure.get("detail") or "RPC protocol mismatch"),
            parsed=parsed_failure,
            detected=parsed_failure.get("detected_protocol") or parsed_failure.get("worker_protocol"),
            required=parsed_failure.get("required_protocol") or parsed_failure.get("expected_protocol"),
            source=f"probe_output:{probe.get('handler')}",
        )
        error.details.update(
            _qualification_failure_payload(
                normalized,
                gates,
                protocol=error.details.get("protocol"),
                detected_protocol=error.details.get("detected_protocol"),
                required_protocol=error.details.get("required_protocol"),
            )
        )
        raise error

    devices = parse_rpc_devices(str(probe.get("stdout") or ""))
    if not devices:
        devices = parse_rpc_devices(combined)
    matching_devices = [
        dict(row)
        for row in devices
        if _normalized_endpoint(str(row.get("endpoint") or "")) == normalized
    ]
    if not matching_devices:
        if combined:
            _record_rpc_probe_failure(normalized, combined)
        compact = " ".join(combined.split())
        reason = "RPC probe returned no device from the endpoint"
        if compact:
            reason = f"{reason}: {compact[:200]}"
        canary_gate = _evaluate_canary_gate(evidence_containers, evaluated_at)
        latency_gate = _evaluate_latency_bandwidth_gate(evidence_containers, evaluated_at)
        gates = [
            _qualification_gate_record(
                mobile_qualification.GATE_DIRECT_LIST_DEVICES,
                "Direct --list-devices",
                status="failed",
                passed=False,
                detail=reason,
                evidence={"probe_handler": probe.get("handler"), "probe_output": combined[:1000]},
                observed_at=evaluated_at,
                evaluated_at=evaluated_at,
            ),
            _qualification_gate_record(
                mobile_qualification.GATE_RPC_PROTOCOL,
                "RPC handshake and protocol",
                status="not_run",
                passed=False,
                detail="No device enumeration to confirm protocol compatibility.",
                evidence=None,
                observed_at=None,
                evaluated_at=evaluated_at,
            ),
            _qualification_gate_record(
                mobile_qualification.GATE_MEMORY_ADMISSION,
                "Memory admission",
                status="not_run",
                passed=False,
                detail="No measured device memory returned by direct probe.",
                evidence=None,
                observed_at=None,
                evaluated_at=evaluated_at,
            ),
            canary_gate,
            latency_gate,
        ]
        error = MobileQualificationError(
            reason,
            status_code=422,
            code="rpc_no_device",
            details={
                "endpoint": normalized,
                "qualified": False,
                "devices": devices,
                "probe_handler": probe.get("handler"),
                "probe_output": combined[:1000],
            },
        )
        error.details.update(
            _qualification_failure_payload(
                normalized,
                gates,
                required_protocol=required_protocol,
            )
        )
        raise error

    probe_detected = _extract_probe_success_protocol(combined)
    protocol_candidates: list[Mapping | None] = []
    if isinstance(context.get("mdns"), Mapping):
        protocol_candidates.append(_mdns_protocol_candidate(context["mdns"]))
    if isinstance(context.get("registry"), Mapping):
        protocol_candidates.append(_registry_protocol_candidate(context["registry"]))
    for source, detected in context.get("protocol_candidates") or []:
        source_text = str(source or "")
        if source_text in {"mdns", "registry", "worker_registry"}:
            continue
        mapped_source = "qualification" if source_text == "persisted" else "state"
        protocol_candidates.append(
            _make_protocol_candidate(mapped_source, detected, fresh=True)
        )
    if probe_detected:
        protocol_candidates.append(
            _make_protocol_candidate(
                "probe_output",
                probe_detected,
                observed_at=evaluated_at,
                fresh=True,
                detail=f"probe_output:{probe.get('handler')}",
            )
        )
    resolved_protocol = _resolve_protocol_evidence(
        protocol_candidates,
        expected_protocol=required_protocol,
    )
    detected_protocol = resolved_protocol.get("detected")
    protocol_source = (
        resolved_protocol.get("protocol_source")
        if resolved_protocol.get("status") == "compatible"
        else ("probe_output" if probe.get("handler") and detected_protocol is None else None)
    )
    if resolved_protocol.get("status") == "mismatch":
        canary_gate = _evaluate_canary_gate(evidence_containers, evaluated_at)
        latency_gate = _evaluate_latency_bandwidth_gate(evidence_containers, evaluated_at)
        parsed_for_error = {
            "detected_protocol": detected_protocol,
            "required_protocol": required_protocol,
            "worker_protocol": detected_protocol,
            "expected_protocol": required_protocol,
            "reason": resolved_protocol.get("reason") or "RPC protocol mismatch",
            "detail": resolved_protocol.get("detail") or resolved_protocol.get("reason") or "RPC protocol mismatch",
            "compatible": False,
            "mismatch": True,
            "status": "mismatch",
        }
        error = _mobile_qualification_mismatch_failure(
            normalized,
            str(parsed_for_error["reason"]),
            parsed=parsed_for_error,
            detected=detected_protocol,
            required=required_protocol,
            source=protocol_source,
        )
        reason_text = str(parsed_for_error["reason"])
        protocol_gate = _qualification_gate_record(
            mobile_qualification.GATE_RPC_PROTOCOL,
            "RPC handshake and protocol",
            status="failed",
            passed=False,
            detail=reason_text,
            evidence=dict(resolved_protocol),
            observed_at=resolved_protocol.get("protocol_observed_at") or evaluated_at,
            evaluated_at=evaluated_at,
        )
        gates = [
            _qualification_gate_record(
                mobile_qualification.GATE_DIRECT_LIST_DEVICES,
                "Direct --list-devices",
                status="passed",
                passed=True,
                detail=f"Direct probe returned {len(matching_devices)} device(s) from {normalized}",
                evidence={
                    "devices": matching_devices,
                    "handler": probe.get("handler"),
                    "command": f"llama-cli --rpc {normalized} --list-devices --verbose",
                    "probe_ok": True,
                },
                observed_at=evaluated_at,
                evaluated_at=evaluated_at,
            ),
            protocol_gate,
            _qualification_gate_record(
                mobile_qualification.GATE_MEMORY_ADMISSION,
                "Memory admission",
                status="not_run",
                passed=False,
                detail="Memory admission not evaluated after protocol mismatch.",
                evidence=None,
                observed_at=None,
                evaluated_at=evaluated_at,
            ),
            canary_gate,
            latency_gate,
        ]
        error.details.update(
            _qualification_failure_payload(
                normalized,
                gates,
                protocol=error.details.get("protocol"),
                detected_protocol=detected_protocol,
                required_protocol=required_protocol,
            )
        )
        raise error

    if detected_protocol is not None:
        protocol_detail = (
            f"RPC {detected_protocol} compatible with RPC {required_protocol}"
        )
    else:
        protocol_detail = (
            f"RPC handshake compatible with RPC {required_protocol} "
            "(version not reported)"
        )
    protocol_record = {
        **dict(resolved_protocol),
        "detected": detected_protocol,
        "required": required_protocol,
        "worker_protocol": detected_protocol,
        "expected_protocol": required_protocol,
        "compatible": True,
        "mismatch": False,
        "status": "compatible",
        "detail": protocol_detail,
        "reason": "",
        "code": "",
        "source": protocol_source,
        "protocol_source": protocol_source,
        "fresh": True if detected_protocol is not None or probe.get("handler") else bool(resolved_protocol.get("fresh")),
        "protocol_fresh": True if detected_protocol is not None or probe.get("handler") else bool(resolved_protocol.get("fresh")),
    }
    direct_gate = _qualification_gate_record(
        mobile_qualification.GATE_DIRECT_LIST_DEVICES,
        "Direct --list-devices",
        status="passed",
        passed=True,
        detail=f"Direct probe returned {len(matching_devices)} device(s) from {normalized}",
        evidence={
            "devices": matching_devices,
            "handler": probe.get("handler"),
            "command": f"llama-cli --rpc {normalized} --list-devices --verbose",
            "probe_ok": True,
        },
        observed_at=evaluated_at,
        evaluated_at=evaluated_at,
    )
    protocol_gate = _qualification_gate_record(
        mobile_qualification.GATE_RPC_PROTOCOL,
        "RPC handshake and protocol",
        status="passed",
        passed=True,
        detail=protocol_detail,
        evidence={
            "detected": detected_protocol,
            "required": required_protocol,
            "compatible": True,
            "status": "compatible",
            "source": protocol_source,
            "handshake_ok": True,
            "probe_handler": probe.get("handler"),
            "observed_at": resolved_protocol.get("protocol_observed_at") or evaluated_at,
        },
        observed_at=resolved_protocol.get("protocol_observed_at") or evaluated_at,
        evaluated_at=evaluated_at,
    )
    total_mib = sum(int(row.get("total_mib") or 0) for row in matching_devices)
    free_mib = sum(int(row.get("free_mib") or 0) for row in matching_devices)
    device_memory = {
        "total_mib": total_mib,
        "free_mib": free_mib,
        "devices": matching_devices,
    }
    memory_gate, device_memory = _evaluate_memory_admission_gate(
        context=context,
        containers=evidence_containers,
        operator_memory=operator_memory if isinstance(operator_memory, Mapping) else None,
        device_memory=device_memory,
        evaluated_at=evaluated_at,
    )
    canary_gate = _evaluate_canary_gate(evidence_containers, evaluated_at)
    latency_gate = _evaluate_latency_bandwidth_gate(evidence_containers, evaluated_at)
    gates = [
        direct_gate,
        protocol_gate,
        memory_gate,
        canary_gate,
        latency_gate,
    ]
    if not mobile_qualification.gates_all_passed(gates):
        gate_breakdown = _qualification_gate_breakdown(gates)
        failed_ids = [
            gate_id
            for gate_id in mobile_qualification.REQUIRED_GATE_IDS
            if not mobile_qualification.gate_passed(gate_breakdown.get(gate_id))
        ]
        reason_parts = [
            str(gate_breakdown[gate_id].get("detail") or gate_id)
            for gate_id in failed_ids
            if gate_id in gate_breakdown
        ]
        message = "Qualification gates incomplete: " + "; ".join(reason_parts)
        error = MobileQualificationError(
            message,
            status_code=422,
            code="qualification_gates_incomplete",
            details=_qualification_failure_payload(
                normalized,
                gates,
                protocol=protocol_record,
                detected_protocol=detected_protocol,
                required_protocol=required_protocol,
                extra={
                    "reason": message,
                    "failed_gate": failed_ids[0] if failed_ids else None,
                    "network": {
                        "reachable": True,
                        "endpoint": normalized,
                        "host": host,
                        "port": port,
                        "transport": "rpc",
                        "probe": "llama-cli --list-devices --verbose",
                    },
                    "device_memory": device_memory,
                },
            ),
        )
        raise error

    qualified_at = evaluated_at
    network = {
        "reachable": True,
        "endpoint": normalized,
        "host": host,
        "port": port,
        "transport": "rpc",
        "probe": "llama-cli --list-devices --verbose",
    }
    gate_breakdown = _qualification_gate_breakdown(gates)
    record_evidence = {
        "source": "operator_probe",
        "probe_ok": True,
        "handler": probe.get("handler"),
        "command": f"llama-cli --rpc {normalized} --list-devices --verbose",
        "devices": matching_devices,
        "raw_output": combined[:4000],
        "protocol_source": protocol_source,
        "attempts": probe.get("attempts") or [],
        "timestamp": qualified_at,
        "gates": gates,
    }
    resolved_name = (
        str(name or "").strip()
        or str(context.get("name") or "").strip()
        or str((existing_worker or {}).get("name") or "").strip()
        or normalized
    )
    record = {
        "endpoint": normalized,
        "name": resolved_name,
        "platform": context.get("platform"),
        "mobile": True,
        "qualified": True,
        "state": worker_states.INFERENCE_QUALIFIED,
        "detected_protocol": detected_protocol,
        "required_protocol": required_protocol,
        "rpc_protocol": detected_protocol,
        "protocol": protocol_record,
        "protocol_source": protocol_source,
        "protocol_fresh": protocol_record.get("protocol_fresh"),
        "protocol_observed_at": protocol_record.get("protocol_observed_at"),
        "protocol_status": "compatible",
        "rpc_compatible": True,
        "gates": gates,
        "gate_breakdown": gate_breakdown,
        "gates_passed": True,
        "required_gates": list(mobile_qualification.REQUIRED_GATE_IDS),
        "network": network,
        "device_memory": device_memory,
        "evidence": record_evidence,
        "qualified_at": qualified_at,
    }
    if device_memory.get("allocatable_mib") is not None:
        record["allocatable_mib"] = device_memory.get("allocatable_mib")
    stored, persisted = mobile_qualification.upsert_qualification(normalized, record)
    row = mobile_qualification.apply_record_to_worker_states(
        stored,
        worker_states_module=worker_states,
        requalify=bool(requalify_flag),
    )
    if row is None:
        raise MobileQualificationError(
            "Qualification was not applied to worker states",
            status_code=500,
            code="qualification_not_applied",
            details={"endpoint": normalized},
        )
    _clear_rpc_probe_failures([normalized])
    return {
        "ok": True,
        "qualified": True,
        "endpoint": normalized,
        "name": row.get("name"),
        "state": row.get("state"),
        "worker_state": row.get("state"),
        "worker": row,
        "qualification": stored,
        "protocol": protocol_record,
        "protocol_source": protocol_source,
        "protocol_fresh": protocol_record.get("protocol_fresh"),
        "protocol_observed_at": protocol_record.get("protocol_observed_at"),
        "protocol_status": "compatible",
        "detected_protocol": detected_protocol,
        "required_protocol": required_protocol,
        "gates": gates,
        "gate_breakdown": gate_breakdown,
        "gates_passed": True,
        "required_gates": list(mobile_qualification.REQUIRED_GATE_IDS),
        "network": network,
        "device_memory": device_memory,
        "devices": matching_devices,
        "evidence": record_evidence,
        "qualified_at": qualified_at,
        "persisted": bool(persisted),
        "requalified": bool(
            isinstance(existing_worker, Mapping)
            and str(existing_worker.get("state") or "") == worker_states.QUARANTINED
        ),
    }

def mobile_qualification_post_response(data: Mapping | None) -> tuple[int, dict]:
    """Build the HTTP response for POST /api/workers/qualify."""
    body = data if isinstance(data, Mapping) else {}
    raw_name = body.get("name")
    if raw_name is not None and not isinstance(raw_name, str):
        message = "name must be a string"
        return 400, {
            "ok": False,
            "error": message,
            "reason": message,
            "code": "invalid_name",
        }
    try:
        result = qualify_mobile_endpoint(
            body.get("endpoint"),
            name=raw_name,
            requalify=_parse_bool_flag(body.get("requalify"), False),
            gate_evidence=body,
            operator_memory=body,
        )
    except MobileQualificationError as exc:
        payload = {
            "ok": False,
            "error": str(exc),
            "reason": str(exc),
            "code": exc.code,
        }
        payload.update(exc.details)
        return exc.status_code, payload
    except Exception as exc:  # noqa: BLE001
        return 500, {"ok": False, "error": str(exc)}
    return 200, result

def apply_persisted_mobile_qualifications(
    path: str | os.PathLike[str] | None = None,
    *,
    requalify: bool = False,
) -> list[dict]:
    """Replay persisted operator qualifications into the worker ladder."""
    try:
        return mobile_qualification.apply_persisted_qualifications(
            path,
            worker_states_module=worker_states,
            requalify=requalify,
        )
    except Exception:  # noqa: BLE001 - startup persistence must not crash server
        return []


def _apply_persisted_mobile_qualifications() -> list[dict]:
    return apply_persisted_mobile_qualifications()


def _attach_probe_failure_observation(
    obs: dict,
    failure: dict | None,
) -> None:
    if not isinstance(failure, dict):
        return
    probe_detail = str(failure.get("detail") or failure.get("reason") or "").strip()
    if probe_detail:
        obs.setdefault("probe_error", probe_detail)
    if failure.get("worker_protocol"):
        obs.setdefault("rpc_protocol", failure.get("worker_protocol"))
    if failure.get("expected_protocol"):
        obs.setdefault("expected_protocol", failure.get("expected_protocol"))
    if failure.get("mismatch"):
        obs["protocol_mismatch"] = True
        obs["rpc_compatible"] = False
        obs["protocol_status"] = "mismatch"
    elif failure.get("code") == "rpc_handshake_failed":
        obs["rpc_compatible"] = False
        obs["protocol_status"] = "failed"


_MOBILE_CONTRACT_ROW_KEYS = (
    "physical_memory",
    "system_available_memory",
    "worker_rss",
    "worker_native_allocations",
    "worker_backend_cache",
    "allocatable_memory",
    "observed_at",
    "telemetry_quality",
    "telemetry_quality_reason",
    "allocatable_basis",
    "allocatable_basis_source",
    "age_s",
    "reserve_mib",
)


def _apply_contract_to_row(
    target: dict,
    contract: Mapping[str, Any],
    *,
    allocatable_source_label: str | None = None,
) -> None:
    """Attach flattened contract + nested memory_contract without inventing data."""
    if not isinstance(target, dict) or not isinstance(contract, Mapping):
        return
    clean = dict(contract)
    target["memory_contract"] = clean
    for key in _MOBILE_CONTRACT_ROW_KEYS:
        target[key] = clean.get(key)
    for key in (
        "physical_memory_mib",
        "system_available_memory_mib",
        "worker_rss_mib",
        "worker_native_allocations_mib",
        "worker_backend_cache_mib",
        "allocatable_memory_mib",
    ):
        target[key] = clean.get(key)
    if clean.get("allocatable_memory") is not None:
        target["allocatable_mib"] = clean.get("allocatable_memory")
        target["allocatable_mib_source"] = (
            allocatable_source_label
            or clean.get("allocatable_basis_source")
            or "telemetry"
        )
        target.setdefault("allocatable_memory_mib", clean.get("allocatable_memory"))
    if clean.get("reserve_mib") is not None:
        target["reserve_mib"] = clean.get("reserve_mib")
    if clean.get("observed_at") and target.get("observed_at") is None:
        target["observed_at"] = clean.get("observed_at")


def _select_mobile_contract(
    mdns_row: Mapping[str, Any] | None,
    registry_row: Mapping[str, Any] | None,
    *,
    now: float | None = None,
    extra_rows: list[Mapping[str, Any]] | None = None,
) -> tuple[dict[str, Any], str]:
    """Select the freshest live mobile telemetry contract from known sources."""
    candidates: list[tuple[dict[str, Any], str]] = []
    if isinstance(registry_row, Mapping):
        stale = bool(
            registry_row.get("stale") is True
            or registry_row.get("metrics_stale") is True
            or str(registry_row.get("agent_state") or "").lower() in {"offline", "stale"}
        )
        if not stale:
            contract = mobile_telemetry.memory_contract(registry_row, now=now)
            candidates.append((contract, "worker_registry"))
    for row in extra_rows or []:
        if isinstance(row, Mapping):
            stale = bool(
                row.get("stale") is True
                or row.get("metrics_stale") is True
                or str(row.get("agent_state") or "").lower() in {"offline", "stale"}
            )
            if not stale:
                candidates.append((mobile_telemetry.memory_contract(row, now=now), "worker_registry"))
    if isinstance(mdns_row, Mapping):
        contract = mobile_telemetry.memory_contract(mdns_row, now=now)
        # mDNS rows cached by mdns_services already carry explicit stale/age_s.
        candidates.append((contract, "mdns"))
    for contract, source in candidates:
        if contract.get("telemetry_quality") in {
            mobile_telemetry.QUALITY_MEASURED,
            mobile_telemetry.QUALITY_ESTIMATED,
        } and contract.get("allocatable_memory") is not None:
            return contract, source
    for contract, source in candidates:
        if contract.get("telemetry_quality") == mobile_telemetry.QUALITY_STALE:
            return contract, source
    if candidates:
        return candidates[0][0], candidates[0][1]
    return mobile_telemetry.memory_contract({}, now=now), "unavailable"


def _annotate_rpc_device_qualification(
    rows: list[dict],
    *,
    phone_hosts: set[str] | None = None,
    mdns_by_ip: Mapping[str, dict] | None = None,
    registry_rows: list[dict] | None = None,
    failures: dict[str, dict] | None = None,
) -> list[dict]:
    """Attach explicit qualification/protocol evidence to RPC device rows.

    Candidate phones discovered via reachability/mDNS are annotated unqualified
    unless the worker qualification ladder already holds inference membership.
    """
    phones = {str(item).strip() for item in (phone_hosts or set()) if str(item).strip()}
    mdns_lookup = mdns_by_ip or {}
    failures_map = dict(failures or {})
    ladder_by_norm: dict[str, dict] = {}
    for state_row in worker_states.snapshot():
        endpoint = str(state_row.get("endpoint") or "")
        if endpoint:
            ladder_by_norm[_normalized_endpoint(endpoint)] = state_row
    annotated: list[dict] = []
    for raw in rows:
        item = dict(raw)
        endpoint = str(item.get("endpoint") or "")
        key = _normalized_endpoint(endpoint)
        host = endpoint_host_port(endpoint)
        host_name = (host[0] if host else "").strip("[]").lower()
        kind = str(item.get("kind") or "").strip().lower()
        ladder = ladder_by_norm.get(key)
        ladder_mobile = bool(
            isinstance(ladder, dict)
            and (
                ladder.get("mobile") is True
                or str(ladder.get("platform") or "").strip().lower()
                in {"android", "ios", "iphone", "ipad", "ipados"}
            )
        )
        mobile = bool(
            item.get("mobile")
            or item.get("phone")
            or kind in {"phone", "unified"}
            or host_name in phones
            or is_mobile_os(item.get("os") or item.get("platform"))
            or ladder_mobile
        )
        failure = failures_map.get(key)
        mdns_row = mdns_lookup.get(host_name) or mdns_lookup.get(
            str(item.get("ip") or "")
        )
        registry_matches: list[dict] = []
        qualification_info = (
            dict(ladder["qualification"])
            if isinstance(ladder, dict) and isinstance(ladder.get("qualification"), dict)
            else None
        )
        if mobile:
            item["mobile"] = True
            item.setdefault("phone", True)
            # Mobile RPC rows are unified-memory phone pools, never generic
            # extra-GPU/extra-CPU pools.  Kind drives the safety reserve and
            # unified:<host> shared group, so normalize before planning and
            # accounting see the row.
            if kind in {"phone", "unified"}:
                item["kind"] = kind
            else:
                if kind:
                    item.setdefault("original_kind", kind)
                item["kind"] = "phone"
            if isinstance(mdns_row, dict):
                protocol = _device_policy.extract_worker_rpc_protocol(mdns_row)
                if protocol and not item.get("rpc_protocol"):
                    item["rpc_protocol"] = protocol
                mdns_allocatable = mobile_rpc_policy.explicit_allocatable_mib(mdns_row)
                if mdns_allocatable is not None and item.get("allocatable_mib") is None:
                    item["allocatable_mib"] = mdns_allocatable
                    item["allocatable_mib_source"] = "mdns"
                item.setdefault("mdns", {
                    "version": mdns_row.get("version"),
                    "txt": dict(mdns_row.get("txt") or {}),
                    "worker_id": mdns_row.get("worker_id"),
                    "proto": mdns_row.get("proto"),
                    "engine": mdns_row.get("engine"),
                    "stale": bool(mdns_row.get("stale")),
                    "age_s": mdns_row.get("age_s"),
                })
            for registry_row in registry_rows or []:
                if not isinstance(registry_row, dict):
                    continue
                endpoints = (
                    registry_row.get("endpoints")
                    if isinstance(registry_row.get("endpoints"), Mapping)
                    else {}
                )
                registry_values = {
                    str(value or "").strip()
                    for value in (
                        endpoints.get("rpc"),
                        endpoints.get("lan"),
                        endpoints.get("tailscale"),
                        registry_row.get("device_id"),
                        registry_row.get("name"),
                    )
                    if str(value or "").strip()
                }
                parsed_values = {
                    _normalized_endpoint(value)
                    for value in registry_values
                    if ":" in value
                }
                hosts = {
                    (endpoint_host_port(value)[0] if endpoint_host_port(value) else value).strip("[]").lower()
                    for value in registry_values
                }
                registry_host = str(
                    registry_row.get("device_id") or registry_row.get("name") or ""
                ).strip().lower()
                if (
                    key in parsed_values
                    or (host_name and host_name in hosts)
                    or (registry_host and registry_host == host_name)
                ):
                    registry_matches.append(dict(registry_row))
                    protocol = _device_policy.extract_worker_rpc_protocol(registry_row)
                    if protocol and not item.get("rpc_protocol"):
                        item["rpc_protocol"] = protocol
                    registry_allocatable = mobile_rpc_policy.explicit_allocatable_mib(registry_row)
                    if registry_allocatable is not None and item.get("allocatable_mib") is None:
                        item["allocatable_mib"] = registry_allocatable
                        item["allocatable_mib_source"] = "worker_registry"
                    break
            # Propagate the normalized mobile telemetry contract (observed_at,
            # quality, explicit alloc, RSS/native/cache fields) onto planner and
            # API rows. Missing values remain null.
            primary_registry = registry_matches[0] if registry_matches else None
            contract, contract_source = _select_mobile_contract(
                mdns_row if isinstance(mdns_row, Mapping) else None,
                primary_registry,
            )
            _apply_contract_to_row(item, contract, allocatable_source_label=contract_source)
            item["mobile_telemetry_source"] = contract_source
            if isinstance(mdns_row, dict):
                item.setdefault("mdns", {
                    "version": mdns_row.get("version"),
                    "txt": dict(mdns_row.get("txt") or {}),
                    "worker_id": mdns_row.get("worker_id"),
                    "proto": mdns_row.get("proto"),
                    "engine": mdns_row.get("engine"),
                    "stale": bool(mdns_row.get("stale")),
                    "age_s": mdns_row.get("age_s"),
                    "observed_at": _iso_timestamp(mdns_row.get("last_seen") or mdns_row.get("observed_at")),
                    "telemetry_quality": contract.get("telemetry_quality"),
                    "allocatable_mib": contract.get("allocatable_memory"),
                    "ram_available_mib": mdns_row.get("ram_mb"),
                    "ram_total_mib": mdns_row.get("total_ram_mb"),
                })
            if ladder is not None:
                state = str(ladder.get("state") or "")
                item["state"] = state
                item["membership"] = state
                item["qualification_state"] = state
                if qualification_info is not None:
                    item["qualification"] = qualification_info
                    gates = qualification_info.get("gates")
                    if gates is not None:
                        item["qualification_gates"] = gates
                    if item.get("allocatable_mib") is None:
                        qual_allocatable = mobile_rpc_policy.explicit_allocatable_mib(
                            qualification_info
                        )
                        if qual_allocatable is not None:
                            item["allocatable_mib"] = qual_allocatable
                            item["allocatable_mib_source"] = "qualification"
                    protocol_meta = qualification_info.get("protocol")
                    if isinstance(protocol_meta, Mapping):
                        detected = protocol_meta.get("detected") or protocol_meta.get(
                            "worker_protocol"
                        )
                        if detected and not item.get("rpc_protocol"):
                            item["rpc_protocol"] = detected
                        required = protocol_meta.get("required") or protocol_meta.get(
                            "expected_protocol"
                        )
                        if required and not item.get("expected_protocol"):
                            item["expected_protocol"] = required
                explicit_qualified = (
                    "qualified" in item and item.get("qualified") is not None
                )
                if not explicit_qualified:
                    item["qualified"] = bool(
                        worker_states.is_inference_member(state)
                        or worker_states.is_serving(state)
                    )
                if not item.get("qualified"):
                    item["device_state"] = "candidate"
                    item["candidate"] = True
                else:
                    if item.get("candidate") is True:
                        item["candidate"] = False
                    if item.get("device_state") == "candidate":
                        item["device_state"] = "available"
            elif "qualified" not in item:
                item["qualified"] = False
                item["device_state"] = "candidate"
                item["candidate"] = True

        # Resolve protocol with authoritative source priority.  Fresh mDNS and
        # authenticated registry telemetry outrank cached probe failures.
        candidates: list[Mapping | None] = []
        if mobile:
            if isinstance(mdns_row, dict):
                candidates.append(_mdns_protocol_candidate(mdns_row))
            for registry_row in registry_matches:
                candidates.append(_registry_protocol_candidate(registry_row))
            if isinstance(qualification_info, Mapping):
                qual_proto = qualification_info.get("protocol")
                if isinstance(qual_proto, Mapping):
                    candidates.append(
                        _protocol_candidate_from_mapping(
                            {**qual_proto, "protocol_source": "qualification", "source": "qualification"},
                            default_source="qualification",
                            fresh=True,
                        )
                    )
        if failure is not None:
            candidates.append(_probe_failure_protocol_candidate(failure))
        if isinstance(item.get("protocol"), Mapping):
            candidates.append(
                _protocol_candidate_from_mapping(
                    item.get("protocol"),
                    default_source=str(item.get("protocol_source") or "state"),
                )
            )
        resolved = _resolve_protocol_evidence(
            candidates,
            expected_protocol=item.get("expected_protocol"),
        )
        if endpoint and resolved.get("fresh") and resolved.get("compatible") is True and resolved.get("mismatch") is False:
            if key in failures_map and str(resolved.get("protocol_source") or "") in {"mdns", "worker_registry", "probe_output"}:
                _clear_rpc_probe_failures([endpoint])
                failures_map.pop(key, None)
        if (
            isinstance(failure, dict)
            and resolved.get("fresh") is True
            and str(resolved.get("protocol_source") or "") == "probe_output"
        ):
            _attach_probe_failure_observation(item, failure)
        _apply_resolved_protocol(item, resolved)
        if resolved.get("status") == "mismatch" and mobile:
            item["qualified"] = False
            item["device_state"] = "candidate"
            item["candidate"] = True
        annotated.append(item)
    return annotated



def _resolve_protocol_for_observation(
    obs: Mapping | None,
    failure: Mapping | None = None,
    *,
    now: float | None = None,
) -> dict:
    """Resolve protocol evidence for a machine/worker/lifecycle observation."""
    item = obs if isinstance(obs, Mapping) else {}
    current = time.time() if now is None else float(now)
    candidates: list[Mapping | None] = []
    protocol_meta = item.get("protocol") if isinstance(item.get("protocol"), Mapping) else None
    if protocol_meta is not None:
        merged_meta = dict(protocol_meta)
        if item.get("protocol_source") and not merged_meta.get("protocol_source"):
            merged_meta["protocol_source"] = item.get("protocol_source")
        if item.get("protocol_fresh") is not None:
            merged_meta.setdefault("fresh", item.get("protocol_fresh"))
        if item.get("protocol_observed_at") and not merged_meta.get("observed_at"):
            merged_meta["observed_at"] = item.get("protocol_observed_at")
        candidates.append(
            _protocol_candidate_from_mapping(
                merged_meta,
                default_source=str(item.get("protocol_source") or "state"),
                now=current,
            )
        )
    mdns_box = item.get("mdns") if isinstance(item.get("mdns"), Mapping) else None
    if mdns_box is not None:
        candidates.append(_mdns_protocol_candidate(mdns_box, now=current))
        registry_box = mdns_box.get("registry")
        if isinstance(registry_box, Mapping):
            candidates.append(_registry_protocol_candidate(registry_box, now=current))
    registry_top = item.get("registry") if isinstance(item.get("registry"), Mapping) else None
    if registry_top is not None:
        candidates.append(_registry_protocol_candidate(registry_top, now=current))
    qualification = item.get("qualification") if isinstance(item.get("qualification"), Mapping) else None
    if isinstance(qualification, Mapping):
        qual_proto = qualification.get("protocol")
        if isinstance(qual_proto, Mapping):
            candidates.append(
                _protocol_candidate_from_mapping(
                    {**dict(qual_proto), "protocol_source": "qualification", "source": "qualification"},
                    default_source="qualification",
                    now=current,
                    fresh=True,
                )
            )
    top_fields: dict = {}
    for source_key, dest_key in (
        ("rpc_protocol", "detected"),
        ("worker_protocol", "detected"),
        ("detected_protocol", "detected"),
        ("expected_protocol", "required"),
        ("required_protocol", "required"),
        ("rpc_compatible", "compatible"),
        ("protocol_compatible", "compatible"),
        ("protocol_mismatch", "mismatch"),
        ("rpc_protocol_mismatch", "mismatch"),
        ("protocol_status", "status"),
        ("rpc_protocol_status", "status"),
        ("protocol_reason", "reason"),
        ("protocol_detail", "detail"),
    ):
        if source_key in item and item.get(source_key) is not None:
            top_fields[dest_key] = item.get(source_key)
    if item.get("protocol_observed_at") is not None:
        top_fields["observed_at"] = item.get("protocol_observed_at")
    if item.get("protocol_source"):
        top_fields["protocol_source"] = item.get("protocol_source")
    if item.get("protocol_fresh") is not None:
        top_fields["fresh"] = item.get("protocol_fresh")
    elif item.get("stale") is True:
        top_fields["fresh"] = False
    candidates.append(
        _protocol_candidate_from_mapping(
            top_fields,
            default_source=str(item.get("protocol_source") or "state"),
            now=current,
        )
    )
    if failure is not None:
        candidates.append(_probe_failure_protocol_candidate(failure, now=current))
    resolved = _resolve_protocol_evidence(
        candidates,
        expected_protocol=item.get("expected_protocol") or item.get("required_protocol"),
        now=current,
    )
    endpoint = item.get("endpoint")
    if endpoint and resolved.get("fresh") and resolved.get("compatible") is True and resolved.get("mismatch") is False:
        if str(resolved.get("protocol_source") or "") in {"mdns", "worker_registry", "probe_output"}:
            _clear_superseded_probe_failure(endpoint, resolved)
    return resolved


def _strip_stale_protocol_error_text(obs: dict) -> None:
    for key in (
        "probe_error",
        "protocol_error",
        "handshake_error",
        "rpc_error",
        "worker_diagnostic",
    ):
        value = obs.get(key)
        if isinstance(value, str) and value.strip() and parse_rpc_probe_failure(value) is not None:
            obs[key] = None


def _sanitize_obs_protocol_flags(obs: dict, resolved: Mapping) -> None:
    if not isinstance(obs, dict) or not isinstance(resolved, Mapping):
        return
    _apply_resolved_protocol(obs, resolved)
    if resolved.get("fresh") is not True:
        _strip_stale_protocol_error_text(obs)
        # Stale cache/probe evidence is never a current mismatch exclusion.
        obs["protocol_mismatch"] = False
        obs["rpc_protocol_mismatch"] = False
        obs["protocol_status"] = "unknown"
        obs["rpc_compatible"] = None
        obs["protocol_status_reason"] = ""
    elif resolved.get("compatible") is True and resolved.get("mismatch") is False:
        _strip_stale_protocol_error_text(obs)
        obs["protocol_mismatch"] = False
        obs["rpc_protocol_mismatch"] = False
        obs["handshake_failed"] = False
        obs["protocol_status"] = "compatible"
        obs["rpc_compatible"] = True
        obs["protocol_reason"] = ""
    elif resolved.get("status") == "mismatch":
        obs["protocol_mismatch"] = True
        obs["rpc_protocol_mismatch"] = True
        obs["protocol_status"] = "mismatch"
        obs["rpc_compatible"] = False


def describe_machine_lifecycle(
    machine: Mapping[str, Any] | None,
    *,
    ladder_state: str | None = None,
    failure: Mapping[str, Any] | None = None,
    required_memory_mib: float | None = None,
) -> dict:
    """Unified lifecycle/exclusion explanation for one machine row."""
    item = dict(machine) if isinstance(machine, Mapping) else {}
    resolved_protocol = _resolve_protocol_for_observation(item, failure)
    obs = dict(item)
    if ladder_state:
        obs["state"] = ladder_state
        obs["membership"] = ladder_state
    reachable = bool(item.get("online")) or item.get("worker") == "up"
    obs["reachable"] = reachable
    obs["worker"] = item.get("worker")
    _sanitize_obs_protocol_flags(obs, resolved_protocol)
    if isinstance(failure, Mapping) and resolved_protocol.get("fresh") is True and str(resolved_protocol.get("protocol_source") or "") == "probe_output":
        _attach_probe_failure_observation(obs, dict(failure))
        _sanitize_obs_protocol_flags(obs, resolved_protocol)
    # Promote nested qualification protocol/metadata into the fields read by
    # the pure membership policy, but keep resolved protocol authoritative.
    qualification = item.get("qualification") if isinstance(item.get("qualification"), Mapping) else {}
    if qualification:
        obs["qualification"] = dict(qualification)
    lifecycle = _device_policy.device_lifecycle(
        obs,
        phone_hosts=_state_phone_hosts({"phone_hosts": item.get("phone_hosts") or []}),
        required_memory_mib=required_memory_mib,
    )
    lifecycle = dict(lifecycle)
    lifecycle_protocol = (
        dict(lifecycle.get("protocol") or {})
        if isinstance(lifecycle.get("protocol"), Mapping)
        else {}
    )
    for key in (
        "protocol_source",
        "source",
        "fresh",
        "protocol_fresh",
        "stale",
        "observed_at",
        "protocol_observed_at",
        "age_s",
    ):
        if key in resolved_protocol:
            lifecycle_protocol.setdefault(key, resolved_protocol.get(key))
    lifecycle["protocol"] = lifecycle_protocol
    lifecycle["protocol_source"] = resolved_protocol.get("protocol_source")
    lifecycle["protocol_fresh"] = bool(resolved_protocol.get("fresh"))
    lifecycle["protocol_observed_at"] = resolved_protocol.get("protocol_observed_at")
    lifecycle.setdefault(
        "qualification_gates",
        item.get("qualification_gates")
        or (qualification.get("gates") if isinstance(qualification, Mapping) else None),
    )
    return lifecycle


def describe_worker_lifecycle(
    row: Mapping[str, Any] | None,
    *,
    failure: Mapping[str, Any] | None = None,
) -> dict:
    """Unified lifecycle/exclusion explanation for one watchdog worker row."""
    item = dict(row) if isinstance(row, Mapping) else {}
    state = str(item.get("state") or "").upper()
    resolved_protocol = _resolve_protocol_for_observation(item, failure)
    obs: dict[str, Any] = {
        "endpoint": item.get("endpoint"),
        "name": item.get("name"),
        "platform": item.get("platform"),
        "mobile": item.get("mobile"),
        "capabilities": item.get("capabilities") if isinstance(item.get("capabilities"), dict) else {},
        "qualification": item.get("qualification") if isinstance(item.get("qualification"), dict) else {},
    }
    if state == "OFFLINE":
        obs["reachable"] = False
    elif state in {"READY", "COMPUTING", "LOADING", "RECOVERING", "CONNECTING", "PROBE_BLOCKED"}:
        obs["reachable"] = True
        obs["worker"] = "up"
    elif state in {"HANDSHAKE_FAILED", "DEGRADED", "FAILED"}:
        obs["reachable"] = True
    else:
        obs["reachable"] = bool(item.get("active_placement"))
    active_evidence_before_failure = bool(
        item.get("active_placement")
        or item.get("active_member")
        or item.get("serving")
    )
    if isinstance(failure, Mapping):
        if (
            not active_evidence_before_failure
            and resolved_protocol.get("fresh") is True
            and str(resolved_protocol.get("protocol_source") or "") == "probe_output"
        ):
            _attach_probe_failure_observation(obs, dict(failure))
    else:
        detail = str(item.get("detail") or "")
        if detail and not active_evidence_before_failure:
            obs["probe_error"] = detail
    if item.get("membership"):
        obs["membership"] = item.get("membership")
    if item.get("inference_member"):
        obs["inference_member"] = True
    if item.get("serving"):
        obs["serving"] = True
    if item.get("active_placement"):
        obs["active_member"] = True
        obs["active_placement"] = True
    active_evidence = bool(
        item.get("active_placement")
        or item.get("active_member")
        or item.get("serving")
    )
    explicit_mismatch = bool(resolved_protocol.get("status") == "mismatch")
    if active_evidence and not explicit_mismatch:
        # Verified active membership/placement outranks stale blank advisory
        # qualification metadata; align qualified/participation/excluded with
        # the serving evidence unless an explicit protocol mismatch exists.
        obs["qualified"] = True
        obs["rpc_compatible"] = True
    elif item.get("qualified") is not None:
        obs["qualified"] = item.get("qualified")
    _sanitize_obs_protocol_flags(obs, resolved_protocol)
    resources = item.get("resources") if isinstance(item.get("resources"), dict) else {}
    available = resources.get("memory_available_mib")
    if isinstance(available, (int, float)) and not isinstance(available, bool) and float(available) > 0:
        obs["memory_available_mib"] = float(available)
        obs["memory_total_mib"] = resources.get("memory_total_mib")
        obs["memory_source"] = "worker_reported"
    elif item.get("serving") or item.get("active_placement"):
        # Verified active placement proves the device was admitted under its
        # measured budget even when advisory telemetry is not repeated here.
        obs["memory_verified"] = True
        obs["memory_source"] = "verified_placement"
    if state in {"HANDSHAKE_FAILED", "DEGRADED", "FAILED"} and failure is None:
        if resolved_protocol.get("status") != "compatible":
            obs.setdefault("protocol_status", "failed")
            if state == "HANDSHAKE_FAILED":
                obs["rpc_compatible"] = False
    elif state in {"HANDSHAKE_FAILED", "DEGRADED", "FAILED"} and resolved_protocol.get("status") != "compatible":
        obs.setdefault("protocol_status", "failed")
        if state == "HANDSHAKE_FAILED":
            obs["rpc_compatible"] = False
    lifecycle = _device_policy.device_lifecycle(obs)
    lifecycle = dict(lifecycle)
    lifecycle_protocol = (
        dict(lifecycle.get("protocol") or {})
        if isinstance(lifecycle.get("protocol"), Mapping)
        else {}
    )
    for key in (
        "protocol_source",
        "source",
        "fresh",
        "protocol_fresh",
        "stale",
        "observed_at",
        "protocol_observed_at",
        "age_s",
    ):
        if key in resolved_protocol:
            lifecycle_protocol.setdefault(key, resolved_protocol.get(key))
    lifecycle["protocol"] = lifecycle_protocol
    lifecycle["protocol_source"] = resolved_protocol.get("protocol_source")
    lifecycle["protocol_fresh"] = bool(resolved_protocol.get("fresh"))
    lifecycle["protocol_observed_at"] = resolved_protocol.get("protocol_observed_at")
    return lifecycle

def _probe_rpc_devices_cli(targets: str, *, timeout: float = 25) -> list[dict]:
    devices: list[dict] = []
    failure_text: list[str] = []
    probe_protocol: str | None = None
    probe_combined = ""
    local = local_llama_cli()
    if local is not None:
        try:
            # Recent llama.cpp builds only print RPC devices in verbose mode.
            # Without it a probe can report the local GPU alone and make the
            # scheduler reject a model that fits across the RPC workers.
            proc = run(
                [str(local), "--rpc", targets, "--list-devices", "--verbose"],
                timeout=timeout,
            )
            combined = (proc.stderr or "") + "\n" + (proc.stdout or "")
            probe_combined = combined
            devices = parse_rpc_devices(proc.stdout or "")
            if not devices:
                devices = parse_rpc_devices(combined)
            if devices:
                probe_protocol = _extract_probe_success_protocol(combined)
            if not devices and combined.strip():
                failure_text.append(combined)
        except (subprocess.TimeoutExpired, OSError) as exc:
            failure_text.append(str(exc))
            devices = []
    if devices:
        pass
    elif SSH_HOST and LLAMA_CLI:
        try:
            proc = run(
                [
                    "ssh",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=8",
                    SSH_HOST,
                    f"{LLAMA_CLI} --rpc {targets} --list-devices --verbose",
                ],
            timeout=timeout,
            )
            combined = (proc.stderr or "") + "\n" + (proc.stdout or "")
            probe_combined = combined
            devices = parse_rpc_devices(proc.stdout or "")
            if not devices:
                devices = parse_rpc_devices(combined)
            if devices:
                probe_protocol = _extract_probe_success_protocol(combined)
            if not devices and combined.strip():
                failure_text.append(combined)
        except (subprocess.TimeoutExpired, OSError) as exc:
            failure_text.append(str(exc))
            devices = []
    if not devices and failure_text:
        _record_rpc_probe_failure(targets, "\n".join(failure_text))
    if devices:
        observed = time.time()
        observed_iso = _iso_timestamp(observed)
        required = getattr(_device_policy, "DEFAULT_EXPECTED_RPC_PROTOCOL", "12.0.0")
        for row in devices:
            if probe_protocol:
                row["rpc_protocol"] = probe_protocol
                row["protocol_source"] = "probe_output"
                row["protocol_fresh"] = True
                row["protocol_observed_at"] = observed_iso
                resolved = _resolve_protocol_evidence(
                    [
                        _make_protocol_candidate(
                            "probe_output",
                            probe_protocol,
                            observed_at=observed,
                            fresh=True,
                            detail="probe output",
                        )
                    ],
                    expected_protocol=row.get("expected_protocol") or required,
                )
                _apply_resolved_protocol(row, resolved)
            row.setdefault("observation_source", "rpc_probe")
            row.setdefault("provenance", "rpc_probe")
            if not row.get("observed_at"):
                row["observed_at"] = observed_iso
        _clear_rpc_probe_failures(
            [str(row.get("endpoint") or "") for row in devices if row.get("endpoint")]
        )
    return devices


def _active_coordinator_devices_by_endpoint(status: dict | None = None) -> dict[str, list[dict]]:
    """Return device observations owned by the live coordinator, by endpoint.

    A serving llama-server keeps its single RPC connection occupied, so a
    second diagnostic ``--list-devices`` probe to an active placement endpoint
    can time out even though the endpoint is healthy. Verified runtime
    placement is authoritative for every endpoint it contains (local or
    remote). Without verified placement evidence, retain the narrower legacy
    loopback membership substitution so remote standby peers can still be
    probed directly.
    """
    if not isinstance(status, dict):
        try:
            status = llama_status()
        except Exception:  # noqa: BLE001
            return {}
    if not status.get("running") or status.get("orphan"):
        return {}

    verified = _verified_placement_context(status)
    if verified.get("active"):
        grouped: dict[str, list[dict]] = {}
        raw_placement = status.get("placement") if isinstance(status, dict) else None
        enumeration = (
            raw_placement.get("device_enumeration")
            if isinstance(raw_placement, dict)
            else None
        )
        source_label = "placement_enumeration"
        complete_rows: list[dict] = []
        if isinstance(enumeration, list) and any(isinstance(row, dict) for row in enumeration):
            complete_rows = [dict(row) for row in enumeration if isinstance(row, dict)]
        else:
            membership = status.get("membership") if isinstance(status, dict) else None
            membership_devices = (
                membership.get("devices") if isinstance(membership, Mapping) else None
            )
            if isinstance(membership_devices, list) and any(
                isinstance(row, dict) for row in membership_devices
            ):
                complete_rows = [dict(row) for row in membership_devices if isinstance(row, dict)]
                source_label = "membership_enumeration"
        selected_obs = _placement_observation_rows(verified)
        if not complete_rows:
            complete_rows = [dict(row) for row in selected_obs]
            source_label = "verified_placement"
        matched_selected: set[int] = set()
        for raw in complete_rows:
            ep = _normalized_endpoint(str(raw.get("endpoint") or ""))
            if not ep:
                continue
            item = dict(raw)
            matched_index = None
            for index, selected_row in enumerate(selected_obs):
                if index in matched_selected:
                    continue
                if _device_rows_match(item, selected_row):
                    matched_index = index
                    break
            if matched_index is not None:
                matched_selected.add(matched_index)
                selected_row = selected_obs[matched_index]
                # Keep measured enumeration fields, overlay selected plan
                # metadata/provenance by device_key identity.
                for key, value in selected_row.items():
                    if key in {
                        "endpoint",
                        "id",
                        "probe_id",
                        "runtime_device_id",
                        "local_device_id",
                        "device_key",
                        "backend_id",
                        "persistent_device_key",
                        "total_mib",
                        "free_mib",
                        "kind",
                        "mobile",
                        "phone",
                    }:
                        if item.get(key) is None and value is not None:
                            item[key] = value
                        continue
                    item[key] = value
                item.update(_device_selection_fields(True, True))
                item.setdefault("exclusion_reason", "")
            else:
                item.update(_device_selection_fields(False, True))
                if not item.get("observation_source"):
                    item["observation_source"] = source_label
                    item.setdefault("provenance", source_label)
            if not item.get("device_key"):
                original_id = str(
                    item.get("probe_id") or item.get("id") or ""
                ).strip()
                if original_id:
                    item["device_key"] = f"{ep}|{original_id}"
            grouped.setdefault(ep, []).append(item)
        for index, selected_row in enumerate(selected_obs):
            if index in matched_selected:
                continue
            item = dict(selected_row)
            ep = _normalized_endpoint(str(item.get("endpoint") or ""))
            if not ep:
                continue
            if not item.get("device_key"):
                original_id = str(
                    item.get("probe_id") or item.get("id") or ""
                ).strip()
                if original_id:
                    item["device_key"] = f"{ep}|{original_id}"
            grouped.setdefault(ep, []).append(item)
        if grouped:
            return grouped

    membership = status.get("membership")
    if not isinstance(membership, dict):
        return {}
    active_endpoints = {
        _normalized_endpoint(ep)
        for ep in membership.get("endpoints") or []
        if str(ep or "").strip()
    }
    if not active_endpoints:
        return {}
    grouped = {}
    for row in membership.get("devices") or []:
        if not isinstance(row, dict):
            continue
        ep = _normalized_endpoint(str(row.get("endpoint") or ""))
        if not ep or ep not in active_endpoints:
            continue
        parsed = endpoint_host_port(ep)
        # Without verified placement only substitute for the loopback/local
        # endpoint owned by this dashboard; remote peers can still be probed.
        if not parsed or parsed[0] not in _LOOPBACK_HOSTS:
            continue
        original_id = str(row.get("id") or "").strip()
        item = {
            "id": original_id or f"RPC{len(grouped.get(ep, []))}",
            "endpoint": ep,
            "total_mib": int(row.get("total_mib") or 0),
            "free_mib": int(row.get("free_mib") or 0),
            "observation_source": "coordinator_membership",
            "provenance": "coordinator_membership",
            "memory_source": "coordinator_membership",
            "observed_at": None,
        }
        device_key = str(row.get("device_key") or row.get("backend_id") or "").strip()
        if not device_key and item["id"]:
            device_key = f"{ep}|{item['id']}"
        if device_key:
            item["device_key"] = device_key
        if original_id:
            item["probe_id"] = str(row.get("probe_id") or original_id)
        grouped.setdefault(ep, []).append(item)
    return grouped


def _list_rpc_devices(targets: str, *, timeout: float = 25) -> list[dict]:
    """Ask llama-cli for device memory on a comma-separated --rpc list.

    Returned rows always use requested-order global ``RPCn`` ids plus their
    preserved persistent ``device_key``. Covered active rows and per-peer
    probes are merged per endpoint in the requested endpoint order.
    """
    if not targets:
        return []
    endpoints = [part.strip() for part in targets.split(",") if part.strip()]
    if not endpoints:
        return []
    active = _active_coordinator_devices_by_endpoint()
    covered: dict[str, list[dict]] = {}
    remaining: list[str] = []
    for endpoint in endpoints:
        rows = active.get(_normalized_endpoint(endpoint))
        if rows:
            covered[_normalized_endpoint(endpoint)] = rows
        else:
            remaining.append(endpoint)
    probed: list[dict] = []
    if remaining:
        probed = _probe_rpc_devices_cli(",".join(remaining), timeout=timeout)
    if not covered:
        return _merge_covered_device_rows(endpoints, {}, probed)
    return _merge_covered_device_rows(endpoints, covered, probed)


def observe_load_failure(endpoints: list[str]) -> LoadFailureObservation:
    """Collect endpoint-scoped diagnostics without changing launch membership."""
    reachability: list[tuple[str, bool | None]] = []
    for endpoint in endpoints:
        try:
            host_port = endpoint_host_port(endpoint)
            if host_port is None:
                reachable = None
            elif not port_open(*host_port):
                reachable = False
            else:
                devices = _list_rpc_devices(endpoint)
                reachable = True if devices else None
        except Exception:
            reachable = None
        reachability.append((endpoint, reachable))
    return LoadFailureObservation(
        source=LOAD_FAILURE_OBSERVATION_SOURCE,
        core_endpoints=tuple(endpoints),
        endpoint_reachability=tuple(reachability),
    )


def _merge_covered_device_rows(
    endpoints: list[str],
    covered: dict[str, list[dict]],
    probed: list[dict],
) -> list[dict]:
    """Merge authoritative covered endpoint rows with probed rows in order.

    Per-endpoint enumeration order is preserved and re-indexed continuously in
    the requested endpoint order to match a joint ``--list-devices`` probe.
    Existing persistent ``device_key`` values are never overwritten.
    """
    covered_norm: dict[str, list[dict]] = {}
    for endpoint, rows in (covered or {}).items():
        key = _normalized_endpoint(str(endpoint))
        if key and isinstance(rows, list):
            covered_norm[key] = [dict(row) for row in rows if isinstance(row, dict)]
    probed_by_endpoint: dict[str, list[dict]] = {}
    for row in probed or []:
        if not isinstance(row, dict):
            continue
        key = _normalized_endpoint(str(row.get("endpoint") or ""))
        if key:
            probed_by_endpoint.setdefault(key, []).append(dict(row))
    fallback_single = (
        len(endpoints) == 1
        and not covered_norm
        and bool(probed)
        and not probed_by_endpoint.get(_normalized_endpoint(endpoints[0]))
    )
    merged: list[dict] = []
    seen_keys: set[str] = set()
    for endpoint in endpoints:
        key = _normalized_endpoint(endpoint)
        rows = covered_norm.get(key)
        if rows is None:
            rows = probed_by_endpoint.get(key, [])
        if not rows and fallback_single:
            rows = []
            for raw_row in probed:
                if not isinstance(raw_row, dict):
                    continue
                item = dict(raw_row)
                old_endpoint = _normalized_endpoint(str(item.get("endpoint") or ""))
                if old_endpoint:
                    old_key = str(item.get("device_key") or "")
                    if old_key.startswith(f"{old_endpoint}|"):
                        item["device_key"] = f"{key}|{old_key.split('|', 1)[1]}"
                item["endpoint"] = key
                rows.append(item)
        for row in rows:
            item = dict(row)
            item["endpoint"] = key or str(row.get("endpoint") or "")
            original_id = str(
                item.get("probe_id") or item.get("id") or ""
            ).strip()
            device_key = str(
                item.get("device_key")
                or item.get("persistent_device_key")
                or item.get("backend_id")
                or ""
            ).strip()
            if not device_key:
                device_key = (
                    f"{item['endpoint']}|{original_id}"
                    if original_id
                    else item["endpoint"]
                )
            if device_key in seen_keys:
                continue
            seen_keys.add(device_key)
            item["device_key"] = device_key
            if original_id and not item.get("probe_id"):
                item["probe_id"] = original_id
            merged.append(item)
    for index, row in enumerate(merged):
        runtime_id = f"RPC{index}"
        row["id"] = runtime_id
        row["runtime_device_id"] = runtime_id
    return merged


def _list_rpc_devices_resilient(
    targets: str,
    *,
    timeout: float = 25,
    active_devices: dict[str, list[dict]] | None = None,
) -> list[dict]:
    """List devices even when one dead/malformed RPC peer would abort a joint query.

    llama-cli --list-devices fails the whole call if any endpoint in --rpc is
    unreachable or returns a bad handshake. Probe jointly first, then fall back
    to per-endpoint queries and merge the answers that work. Verified active
    placement endpoints are never probed through llama-cli compatibility
    discovery; their last verified device observations are used directly.
    """
    endpoints = [part.strip() for part in targets.split(",") if part.strip()]
    active_map = (
        active_devices
        if active_devices is not None
        else _active_coordinator_devices_by_endpoint()
    )
    covered: dict[str, list[dict]] = {}
    remaining: list[str] = []
    for endpoint in endpoints:
        rows = active_map.get(_normalized_endpoint(endpoint))
        if rows:
            covered[endpoint] = rows
        else:
            remaining.append(endpoint)
    if not remaining:
        return _merge_covered_device_rows(endpoints, covered, [])
    probe_targets = ",".join(remaining)
    # A dead peer can make llama-cli wait for its full process timeout. A
    # short TCP preflight keeps diagnostics bounded while retaining the joint
    # probe whenever every endpoint in the requested set is reachable.
    reachable: list[str] = []
    for endpoint in remaining:
        hostport = endpoint_host_port(endpoint)
        if hostport and port_open(hostport[0], hostport[1], timeout=min(0.8, timeout)):
            reachable.append(endpoint)
    if len(reachable) != len(remaining):
        merged: list[dict] = []
        for endpoint in reachable:
            merged.extend(_list_rpc_devices(endpoint, timeout=timeout))
        return _merge_covered_device_rows(endpoints, covered, merged)

    joint = _list_rpc_devices(probe_targets, timeout=timeout)
    if joint:
        return _merge_covered_device_rows(endpoints, covered, joint)
    if len(remaining) <= 1:
        return _merge_covered_device_rows(endpoints, covered, joint)
    merged = []
    for endpoint in remaining:
        hostport = endpoint_host_port(endpoint)
        if hostport and not port_open(hostport[0], hostport[1], timeout=0.8):
            continue
        merged.extend(_list_rpc_devices(endpoint, timeout=timeout))
    return _merge_covered_device_rows(endpoints, covered, merged)


def refresh_rpc(
    force: bool = False,
    *,
    scope: str = "all",
    llama: dict | None = None,
) -> list[dict]:
    now = time.time()
    with _lock:
        if not force and now - _cache["rpc_at"] < 20 and _cache["rpc"]:
            return list(_cache["rpc"])
    # Ensure the live worker list is current before building --rpc targets.
    if scope in {"core", SERVER_ONLY_PROFILE_NAME, COLLECTIVE_PROFILE_NAME}:
        targets = rpc_targets(scope=scope)
    else:
        discover_live_workers(force=force)
        targets = rpc_targets()
    if not targets:
        with _lock:
            if force:
                _cache["rpc"] = []
                return []
            return list(_cache["rpc"] or [])

    status = llama if isinstance(llama, dict) else None
    active_map = _active_coordinator_devices_by_endpoint(status) if status else {}
    verified_ctx = _verified_placement_context(status)
    endpoints = [part.strip() for part in targets.split(",") if part.strip()]
    covered: dict[str, list[dict]] = {}
    remaining: list[str] = []
    for endpoint in endpoints:
        rows = active_map.get(_normalized_endpoint(endpoint))
        if rows:
            covered[endpoint] = rows
        else:
            remaining.append(endpoint)
    timeout = 8 if scope in {"core", SERVER_ONLY_PROFILE_NAME, COLLECTIVE_PROFILE_NAME} else 25
    probed: list[dict] = []
    did_probe = False
    cached: list[dict] = []
    if verified_ctx.get("active"):
        with _lock:
            cached = [dict(row) for row in (_cache.get("rpc") or []) if isinstance(row, dict)]
    selected_rows = _active_selected_device_rows(verified_ctx)
    if verified_ctx.get("active") and covered:
        # Active placement can select only a subset of devices on an endpoint
        # (for example PC CPU without the PC GPU). Merge prior cached sibling
        # rows back into the inventory, preserving their original provenance
        # and timestamps rather than dropping known hardware mid-serving.
        cached_by_endpoint: dict[str, list[dict]] = {}
        for row in cached:
            endpoint_key = _normalized_endpoint(str(row.get("endpoint") or ""))
            if endpoint_key:
                cached_by_endpoint.setdefault(endpoint_key, []).append(row)
        covered = {
            endpoint: _merge_endpoint_inventory_rows(
                rows,
                cached_by_endpoint.get(_normalized_endpoint(str(endpoint)), []),
                selected_rows=selected_rows,
            )
            for endpoint, rows in covered.items()
        }
    if remaining and verified_ctx.get("active"):
        # Never run blocking llama-cli compatibility discovery while verified
        # inference is active. Preserve cached rows for non-active endpoints.
        remaining_keys = {_normalized_endpoint(ep) for ep in remaining}
        probed = [
            row
            for row in cached
            if _normalized_endpoint(str(row.get("endpoint") or "")) in remaining_keys
        ]
        for row in probed:
            row.setdefault("observation_source", "rpc_cache")
            row.setdefault("provenance", "rpc_cache")
    elif remaining:
        did_probe = True
        if covered:
            probed = _list_rpc_devices_resilient(
                ",".join(remaining),
                timeout=timeout,
                active_devices=active_map,
            )
        else:
            probed = _list_rpc_devices_resilient(
                ",".join(remaining),
                timeout=timeout,
            )
    devices = _merge_covered_device_rows(endpoints, covered, probed)
    probe_observed_at = time.time() if did_probe and probed else 0.0
    rows_with_provenance: list[dict] = []
    for row in devices:
        item = dict(row)
        if not item.get("observation_source"):
            item["observation_source"] = "rpc_probe"
        if not item.get("provenance"):
            item["provenance"] = item["observation_source"]
        if not item.get("observed_at") and probe_observed_at and not covered.get(
            _normalized_endpoint(str(item.get("endpoint") or ""))
        ):
            item["observed_at"] = _iso_timestamp(probe_observed_at)
        rows_with_provenance.append(item)
    if rows_with_provenance:
        devices = rows_with_provenance
    devices = _annotate_device_selection_flags(
        devices,
        selected_rows=selected_rows,
        active=bool(verified_ctx.get("active")),
    )
    if devices:
        _clear_rpc_probe_failures(
            sorted(
                {
                    str(row.get("endpoint") or "")
                    for row in devices
                    if row.get("endpoint")
                }
            )
        )
    with _lock:
        live_rows = list(_cache.get("live") or [])
        phone_hosts = set(_cache.get("phone_hosts") or set())
    endpoint_os: dict[str, str] = {}
    for row in live_rows:
        os_name = str(row.get("os") or "")
        if row.get("endpoint"):
            endpoint_os[str(row["endpoint"])] = os_name
        if row.get("ip"):
            endpoint_os[str(row["ip"])] = os_name
        if row.get("mobile") or is_mobile_os(os_name):
            if row.get("ip"):
                phone_hosts.add(str(row["ip"]))
    if devices:
        devices = correct_mobile_device_memory(
            devices,
            phone_hosts=phone_hosts,
            endpoint_os=endpoint_os,
        )
        for row in devices:
            endpoint = str(row.get("endpoint") or "")
            parsed_ep = endpoint_host_port(endpoint)
            ep_host = (parsed_ep[0] if parsed_ep else "").strip("[]").lower()
            row_os = str(
                endpoint_os.get(endpoint)
                or endpoint_os.get(ep_host)
                or row.get("os")
                or row.get("platform")
                or ""
            ).lower()
            kind = str(row.get("kind") or "").strip().lower()
            mobile_row = bool(
                row.get("mobile")
                or row.get("phone")
                or kind in {"phone", "unified"}
                or (ep_host and ep_host in phone_hosts)
                or is_mobile_os(row_os)
            )
            if mobile_row:
                if kind not in {"phone", "unified"} and kind:
                    row.setdefault("original_kind", kind)
                row["kind"] = kind if kind in {"phone", "unified"} else "phone"
                row["mobile"] = True
                row.setdefault("phone", True)

    with _lock:
        if devices:
            cache_devices = list(devices)
            if scope in {"core", SERVER_ONLY_PROFILE_NAME}:
                # A scoped refresh (for example the core profile used for a
                # baseline deployment) only probed its own endpoints. Preserve
                # cached rows for other endpoints (qualified mobile standby
                # workers, sibling profiles) so the global inventory and
                # replacement previews do not lose them.
                scoped_endpoints = {
                    _normalized_endpoint(str(ep))
                    for ep in endpoints
                    if str(ep or "").strip()
                }
                existing_endpoints = {
                    _normalized_endpoint(str(row.get("endpoint") or ""))
                    for row in cache_devices
                    if isinstance(row, Mapping)
                }
                for cached_row in list(_cache.get("rpc") or []):
                    if not isinstance(cached_row, Mapping):
                        continue
                    cached_endpoint = _normalized_endpoint(
                        str(cached_row.get("endpoint") or "")
                    )
                    if (
                        cached_endpoint
                        and cached_endpoint not in scoped_endpoints
                        and cached_endpoint not in existing_endpoints
                    ):
                        cache_devices.append(dict(cached_row))
                        existing_endpoints.add(cached_endpoint)
            _cache["rpc"] = cache_devices
            _cache["rpc_at"] = time.time()
            if did_probe and probed:
                _cache["rpc_observed_at"] = time.time()
            elif covered:
                # Placement fallback is not a fresh RPC probe measurement.
                _cache["rpc_observed_at"] = 0.0
            return list(devices)
        if force:
            _cache["rpc"] = []
            return []
        return list(_cache["rpc"] or [])


def ollama_api(path: str, payload: dict | None = None, timeout: float = 8) -> tuple[int, dict | str]:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:11434{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if payload is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode()
            try:
                return resp.status, json.loads(body)
            except json.JSONDecodeError:
                return resp.status, body
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode(errors="replace")
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, raw
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return 0, str(exc)


def ollama_state() -> dict:
    code, tags = ollama_api("/api/tags", timeout=4)
    running = code == 200 and isinstance(tags, dict)
    models = []
    if running:
        for item in tags.get("models", []):
            models.append(
                {
                    "name": item.get("name"),
                    "size": item.get("size") or 0,
                    "parameter_size": (item.get("details") or {}).get("parameter_size") or "",
                    "quant": (item.get("details") or {}).get("quantization_level") or "",
                    "remote": bool(item.get("remote_host")),
                }
            )
    _ps_code, ps = ollama_api("/api/ps", timeout=4)
    loaded = []
    if isinstance(ps, dict):
        for item in ps.get("models", []):
            loaded.append(
                {
                    "name": item.get("name") or item.get("model"),
                    "size": item.get("size") or 0,
                    "vram": item.get("size_vram") or 0,
                }
            )
    return {"running": running, "models": models, "loaded": loaded}


def nvidia_gpus() -> list[dict]:
    try:
        proc = run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            timeout=8,
        )
    except (subprocess.TimeoutExpired, OSError):
        return []
    gpus = []
    for line in proc.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3 or not parts[1].isdigit():
            continue
        total = int(parts[1]) * 1024 * 1024
        free = int(parts[2]) * 1024 * 1024
        gpus.append({"name": parts[0], "total": total, "free": free})
    return gpus


def listen_addresses(port: int) -> list[str]:
    try:
        proc = run(["netstat", "-ano", "-p", "tcp"], timeout=8)
    except (subprocess.TimeoutExpired, OSError):
        return []
    found = []
    token = f":{port}"
    for line in proc.stdout.splitlines():
        if "LISTENING" in line and token in line:
            parts = line.split()
            if len(parts) >= 2:
                found.append(parts[1])
    return found


def normalize_schedule_mode(mode: str | None) -> str:
    normalized = _normalize_schedule_mode_value(mode)
    return normalized if normalized in SCHEDULE_MODES else "fastest"


_RUNTIME_VERSION_CACHE: dict[
    tuple[str, int], tuple[float, str | None, str | None]
] = {}
_RUNTIME_VERSION_CACHE_LOCK = threading.Lock()


def _cached_llama_runtime_version() -> str | None:
    """Return the latest probed llama runtime version without doing I/O."""
    try:
        with _RUNTIME_VERSION_CACHE_LOCK:
            rows = list(_RUNTIME_VERSION_CACHE.values())
    except (NameError, RuntimeError):
        return None
    for _captured, version, _error in reversed(rows):
        if isinstance(version, str) and version.strip():
            return version.strip()
    return None


def _llama_runtime_version(status: dict) -> tuple[str | None, str | None]:
    if not status.get("running"):
        return None, None
    if (
        status.get("healthy") is not True
        or status.get("orphan") is True
    ):
        return None, "Runtime version is unavailable for an unhealthy or orphan coordinator."
    url = str(status.get("url") or "").rstrip("/")
    pid = status.get("pid")
    if not url or isinstance(pid, bool) or not isinstance(pid, int):
        return None, "Runtime version probe requires the dashboard coordinator PID and URL."
    key = (url, pid)
    now = time.monotonic()
    with _RUNTIME_VERSION_CACHE_LOCK:
        cached = _RUNTIME_VERSION_CACHE.get(key)
        if cached and now - cached[0] < 30:
            return cached[1], cached[2]

    version = None
    errors: list[str] = []
    # Newer builds expose /version; the current b13501 server returns 404 for
    # /version and reports its build in /props.build_info instead.
    for endpoint, extractor in (
        ("/version", lambda payload: payload.get("version")),
        (
            "/props",
            lambda payload: payload.get("build_info")
            or (payload.get("system_info") or {}).get("build_info")
            if isinstance(payload.get("system_info"), dict)
            else payload.get("build_info"),
        ),
    ):
        try:
            with urllib.request.urlopen(f"{url}{endpoint}", timeout=1.5) as response:
                payload = json.loads(response.read(65536).decode("utf-8", errors="replace"))
            candidate = extractor(payload) if isinstance(payload, dict) else None
            if isinstance(candidate, str) and candidate.strip():
                version = candidate.strip()
                break
            errors.append(f"{endpoint} returned no version string")
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            errors.append(f"{endpoint}: {exc}")
    error = None if version else ("Runtime version probe failed: " + "; ".join(errors))

    with _RUNTIME_VERSION_CACHE_LOCK:
        _RUNTIME_VERSION_CACHE[key] = (time.monotonic(), version, error)
    return version, error


def adaptive_scheduler_state(
    schedule_mode: str,
    llama: dict | None = None,
) -> dict:
    """Expose measured benchmark history and conservative profile evidence."""
    selected = {
        "fastest": "express",
        "balanced": "balanced",
        "max_capacity": "maximum_capacity",
    }.get(normalize_schedule_mode(schedule_mode))
    status = llama if isinstance(llama, dict) else {}
    runtime_version, runtime_version_error = _llama_runtime_version(status)
    fingerprint = adaptive_schedule_profiles.current_fingerprint_from_status(
        status,
        runtime_version=runtime_version,
    )
    runs = adaptive_schedule_profiles.read_benchmark_runs()
    history = adaptive_schedule_profiles.benchmark_history_records(runs)
    profiles = adaptive_schedule_profiles.build_api_profiles(
        runs,
        selected=selected,
        fingerprint=fingerprint,
    )
    return {
        "schedule_fingerprint": fingerprint,
        "schedule_fingerprint_error": runtime_version_error,
        "benchmark_history": history,
        "schedule_profiles": profiles,
    }


def machine_free_bytes(machine: dict) -> int:
    """Free bytes for one machine without double-counting unified mobile pools.

    Mobile / gpu_only units expose the same physical pool as both ram_* and
    gpus[]; count it once via ram_free. Discrete GPUs on non-mobile hosts are
    added on top of system RAM.
    """
    ram_free = int(machine.get("ram_free") or 0)
    if machine.get("mobile") or machine.get("gpu_only"):
        return ram_free
    free = ram_free
    for gpu in machine.get("gpus") or []:
        if gpu.get("note"):
            continue
        free += int(gpu.get("free") or 0)
    return free


def cluster_memory_summary(
    machines: list[dict],
    *,
    available_for_model_bytes: int | None = None,
) -> dict:
    """Cluster free-memory figures with online-worker and model budgets."""
    total_free = 0
    online_workers = 0
    for machine in machines:
        if not machine.get("online"):
            continue
        free = machine_free_bytes(machine)
        total_free += free
        if machine.get("worker") == "up":
            online_workers += free
    return {
        "memory_total_free_bytes": total_free,
        "memory_online_workers_bytes": online_workers,
        "memory_available_for_model_bytes": available_for_model_bytes,
    }


def layer_note(machines: list[dict], *, mode: str = "fastest") -> str:
    bits = []
    for machine in machines:
        if machine.get("worker") != "up":
            continue
        share = machine.get("layer_share")
        if not share:
            continue
        parts = ", ".join(
            f"{part['name']} {part['share'] * 100:.1f}%" for part in machine.get("layer_parts") or []
        )
        label = f"{machine['name']} {share * 100:.0f}%"
        bits.append(f"{label} ({parts})" if parts else label)
    lead = (
        f"Predicted shares ({mode}) follow usable free memory on online RPC workers. "
        "GPU memory is not boosted. "
    )
    if not bits:
        return lead + "No online RPC worker has a predicted allocation."
    return lead + " ".join(bits) + "."


def device_bytes(dev: dict) -> tuple[int, int]:
    scale = 1024 * 1024
    return dev["total_mib"] * scale, dev["free_mib"] * scale


def _online_worker_endpoints(machines: list[dict], rpc: list[dict]) -> set[str]:
    """Endpoints belonging to machines whose RPC worker is up."""
    up_ips: set[str] = set()
    up_names: set[str] = set()
    for machine in machines:
        if machine.get("worker") != "up":
            continue
        if machine.get("ip"):
            up_ips.add(machine["ip"])
        if machine.get("name"):
            up_names.add(machine["name"])
        # Local PC often reports via 127.0.0.1
        if PC_NAME and machine.get("name") == PC_NAME:
            up_ips.update({"127.0.0.1", "localhost"})
        if SERVER_NAME and machine.get("name") == SERVER_NAME:
            up_ips.update({"127.0.0.1", "localhost"})
            if SERVER_PROBE_HOST:
                up_ips.add(SERVER_PROBE_HOST)
    endpoints: set[str] = set()
    for device in rpc:
        endpoint = str(device.get("endpoint") or "")
        if not endpoint:
            continue
        host = endpoint.rsplit(":", 1)[0]
        named = LAYER_ENDPOINTS.get(
            next((n for n in up_names if LAYER_ENDPOINTS.get(n) == endpoint), ""),
            "",
        )
        if host in up_ips or endpoint == named or endpoint in {
            LAYER_ENDPOINTS.get(n) for n in up_names if LAYER_ENDPOINTS.get(n)
        }:
            endpoints.add(endpoint)
    return endpoints


def _enrich_gguf_model(row: dict) -> dict:
    """Attach cached GGUF metadata to a model catalog row without fabricating it."""
    item = dict(row)
    path_text = str(item.get("path") or "").strip()
    path = Path(path_text) if path_text else None
    metadata: dict | None = None
    if path is None or not path.is_file():
        item["metadata_ok"] = None
        item["metadata_error"] = None
        item["metadata_source"] = None
        item["available"] = False
        item["file_status"] = "missing"
        return item
    try:
        stat = path.stat()
        key = (str(path), int(stat.st_mtime_ns), int(stat.st_size))
    except OSError:
        key = None
    if key is not None:
        with _model_metadata_lock:
            metadata = _model_metadata_cache.get(key)
    if metadata is None:
        metadata = inspect_model_metadata(path, item)
        if key is not None:
            with _model_metadata_lock:
                if len(_model_metadata_cache) > 64:
                    _model_metadata_cache.clear()
                _model_metadata_cache[key] = dict(metadata)
    if not isinstance(metadata, dict):
        metadata = inspect_model_metadata(item.get("id") or "", item)
    item["metadata_ok"] = bool(metadata.get("ok"))
    item["metadata_error"] = metadata.get("error")
    item["metadata_source"] = metadata.get("metadata_source")
    item["available"] = bool(metadata.get("available"))
    item["file_status"] = "available" if item["available"] else "error"
    for key in (
        "architecture",
        "n_layers",
        "transformer_blocks",
        "prediction_blocks",
        "prediction_layers",
        "context_length",
        "moe",
        "expert_count",
        "block_count",
        "file_size_bytes",
        "file_size_mib",
        "tensor_weight_bytes",
        "tensor_weight_mib",
    ):
        if metadata.get(key) is not None:
            item[key] = metadata.get(key)
    if metadata.get("quant") and not item.get("quant"):
        item["quant"] = metadata.get("quant")
    return item


def _enriched_gguf_models() -> list[dict]:
    return [_enrich_gguf_model(dict(row)) for row in list_gguf_models()]


def _state_phone_hosts(state: Mapping | None, phones_override: set[str] | None = None) -> set[str]:
    phone_hosts = set(phones_override or ())
    if isinstance(state, Mapping):
        for value in state.get("phone_hosts") or []:
            text = str(value or "").strip()
            if text:
                phone_hosts.add(text)
        for machine in state.get("machines") or []:
            if not isinstance(machine, Mapping):
                continue
            if machine.get("mobile") or is_mobile_os(machine.get("os")):
                for key in ("ip", "lan_ip", "tailscale_ip"):
                    text = str(machine.get(key) or "").strip()
                    if text:
                        phone_hosts.add(text)
    if PHONE_HOST:
        phone_hosts.add(PHONE_HOST)
    if PHONE_PROBE_HOST:
        phone_hosts.add(PHONE_PROBE_HOST)
    return phone_hosts


_PREVIEW_QUALIFIED_TOKENS = frozenset(
    {
        "inferencequalified",
        "activeworker",
        "jointlyverified",
        "qualified",
        "rpcqualified",
        "serving",
        "available",
        "standby",
    }
)
_PREVIEW_UNQUALIFIED_TOKENS = frozenset(
    {
        "discovered",
        "reachable",
        "individuallyverified",
        "candidate",
        "unqualified",
        "quarantined",
        "offline",
        "discoveryonly",
    }
)
_PREVIEW_GENERIC_PHONE_CODES = frozenset(
    {
        "",
        "phone_awaiting_qualification",
        "rpc_unqualified",
        "rpc_qualification_required",
        "qualification_required",
    }
)


def _preview_flag(value: object) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
            "allow",
            "allowed",
            "ok",
            "pass",
            "compatible",
        }
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value != 0
    return bool(value)


def _preview_token(value: object) -> str:
    text = str(value or "").strip().lower()
    return re.sub(r"[^a-z0-9]+", "", text)


def _preview_merge_protocol(
    existing: Mapping | None,
    incoming: Mapping | None,
) -> dict:
    result = dict(existing) if isinstance(existing, Mapping) else {}
    if not isinstance(incoming, Mapping):
        return result
    for key, value in incoming.items():
        if value is None:
            continue
        if key in {"detected", "worker_protocol", "detected_protocol"}:
            if not result.get("detected") and not result.get("worker_protocol"):
                result[key] = value
            elif key == "detected" and not result.get("detected"):
                result[key] = value
        elif key in {"required", "expected_protocol", "required_protocol"}:
            if not result.get("required") and not result.get("expected_protocol"):
                result[key] = value
        elif key == "status":
            current = str(result.get("status") or "").strip().lower()
            incoming_status = str(value or "").strip().lower()
            if not current or current == "unknown" or incoming_status == "mismatch":
                result[key] = value
        elif key == "compatible":
            current = result.get("compatible")
            if current is None or (current is True and value is False):
                result[key] = value
        elif key == "mismatch":
            if result.get("mismatch") is None or (not result.get("mismatch") and value):
                result[key] = value
        elif key in {"reason", "detail", "message", "code"}:
            current_text = str(result.get(key) or "").strip()
            incoming_text = str(value or "").strip()
            if not incoming_text:
                continue
            generic_current = current_text.lower() in {
                "",
                "unknown",
                "rpc protocol metadata is unavailable",
                "protocol metadata unavailable",
            }
            incoming_mismatch = str(incoming.get("status") or "").strip().lower() == "mismatch"
            if generic_current or (incoming_mismatch and "detected" in incoming_text.lower()):
                result[key] = value
            elif key in {"reason", "detail"} and not result.get(key):
                result[key] = value
        elif result.get(key) in (None, "", "unknown"):
            result[key] = value
    return result


def _preview_merge_obs(target: dict, source: Mapping | None, *, overwrite: bool) -> None:
    if not isinstance(source, Mapping):
        return
    scalar_keys = (
        "mobile",
        "phone",
        "is_phone",
        "kind",
        "platform",
        "os",
        "os_name",
        "online",
        "reachable",
        "worker",
        "worker_state",
        "serving",
        "active_member",
        "qualified",
        "rpc_qualified",
        "inference_qualified",
        "qualification_state",
        "membership",
        "membership_state",
        "state",
        "device_state",
        "protocol_status",
        "rpc_protocol_status",
        "rpc_compatible",
        "protocol_compatible",
        "protocol_mismatch",
        "rpc_protocol_mismatch",
        "probe_error",
        "protocol_error",
        "handshake_error",
        "rpc_error",
        "worker_diagnostic",
        "detail",
        "error",
        "memory_available_mib",
        "available_mib",
        "free_mib",
        "memory_total_mib",
        "total_mib",
        "physical_total_mib",
        "reported_free_mib",
        "memory_source",
        "resource_provenance",
        "ram_free",
        "ram_total",
        "lifecycle_stage",
        "allocatable_mib",
        "allocatable_mib_source",
        "allocatable_memory",
        "allocatable_memory_mib",
        "allocatable_basis",
        "allocatable_basis_source",
        "physical_memory",
        "system_available_memory",
        "worker_rss",
        "worker_native_allocations",
        "worker_backend_cache",
        "telemetry_quality",
        "telemetry_quality_reason",
        "observed_at",
    )
    for key in scalar_keys:
        if key not in source:
            continue
        value = source.get(key)
        if value is None:
            continue
        if key == "physical_total_mib" and source.get("memory_total_mib") is None:
            target.setdefault("memory_total_mib", value)
            continue
        if key == "reported_free_mib" and source.get("memory_available_mib") is None and source.get("free_mib") is None:
            target.setdefault("memory_available_mib", value)
            continue
        current = target.get(key)
        current_empty = current is None or current == "" or (
            isinstance(current, str) and current.strip().lower() == "unknown"
        )
        if overwrite or current_empty:
            target[key] = value
    for key in ("protocol",):
        if isinstance(source.get(key), Mapping):
            target["protocol"] = _preview_merge_protocol(target.get(key), source.get(key))
    for key in ("qualification",):
        if isinstance(source.get(key), Mapping):
            existing = target.get(key) if isinstance(target.get(key), Mapping) else {}
            merged = dict(existing)
            for subkey, subvalue in source[key].items():
                if subvalue is not None and (overwrite or subkey not in merged):
                    merged[subkey] = subvalue
            target[key] = merged
    if overwrite:
        for key in ("rpc_protocol", "worker_protocol", "expected_protocol"):
            value = source.get(key)
            if value is not None and not target.get(key):
                target[key] = value
    else:
        for key in ("rpc_protocol", "worker_protocol", "expected_protocol"):
            value = source.get(key)
            if value is not None and target.get(key) in (None, ""):
                target[key] = value


def _preview_evidence_index(state_map: Mapping) -> dict:
    by_endpoint: dict[str, list[tuple[str, Mapping]]] = {}
    by_host: dict[str, list[tuple[str, Mapping]]] = {}

    def add(source_name: str, row: object) -> None:
        if not isinstance(row, Mapping):
            return
        endpoint = str(row.get("endpoint") or "").strip()
        hosts: set[str] = set()
        if endpoint:
            key = _normalized_endpoint(endpoint)
            if key:
                by_endpoint.setdefault(key, []).append((source_name, row))
            parsed = endpoint_host_port(endpoint)
            if parsed:
                hosts.add(parsed[0].strip("[]").lower())
        for field in ("ip", "host", "lan_ip", "tailscale_ip"):
            text = str(row.get(field) or "").strip().strip("[]").lower()
            if text:
                hosts.add(text)
        for host_key in hosts:
            by_host.setdefault(host_key, []).append((source_name, row))

    accounting = state_map.get("memory_accounting")
    if isinstance(accounting, Mapping):
        for row in accounting.get("endpoints") or []:
            add("accounting", row)
        for row in accounting.get("mobile_candidates") or []:
            add("mobile_candidate", row)
    for row in state_map.get("workers_status") or []:
        add("worker", row)
    for row in state_map.get("rpc") or []:
        add("rpc", row)
    for row in state_map.get("machines") or []:
        add("machine", row)
    return {
        "by_endpoint": by_endpoint,
        "by_host": by_host,
    }


def _preview_sources_for(row: Mapping, index: Mapping) -> list[Mapping]:
    endpoint = str(row.get("endpoint") or "").strip()
    sources: list[tuple[str, Mapping]] = []
    order = {
        "accounting": 0,
        "mobile_candidate": 1,
        "worker": 2,
        "machine": 3,
        "rpc": 4,
    }
    seen_ids: set[int] = set()

    def collect(key_values: list[tuple[str, list[tuple[str, Mapping]]]]) -> None:
        for _bucket, items in key_values:
            for source_name, source_row in items or []:
                if id(source_row) in seen_ids:
                    continue
                seen_ids.add(id(source_row))
                sources.append((source_name, source_row))

    if endpoint:
        key = _normalized_endpoint(endpoint)
        collect([("endpoint", index.get("by_endpoint", {}).get(key, []))])
        parsed = endpoint_host_port(endpoint)
        if parsed:
            host = parsed[0].strip("[]").lower()
            collect([("host", index.get("by_host", {}).get(host, []))])
    if not endpoint:
        for field in ("ip", "host", "lan_ip", "tailscale_ip"):
            host = str(row.get(field) or "").strip().strip("[]").lower()
            if host:
                collect([("host", index.get("by_host", {}).get(host, []))])
                break
    sources.sort(key=lambda item: order.get(item[0], 0))
    return [source_row for _source_name, source_row in sources]


def _preview_protocol_from_obs(obs: Mapping) -> tuple[dict, str | None, str | None]:
    resolved = _resolve_protocol_for_observation(obs)
    return dict(resolved), resolved.get("detected"), resolved.get("required")


def _preview_obs_explicitly_qualified(obs: Mapping) -> bool:
    qualification = obs.get("qualification")
    for key in ("qualified", "rpc_qualified", "inference_qualified"):
        if key in obs and obs.get(key) is not None:
            return _preview_flag(obs.get(key))
    if isinstance(qualification, Mapping):
        if qualification.get("qualified") is not None:
            return _preview_flag(qualification.get("qualified"))
        if qualification.get("state"):
            token = _preview_token(qualification.get("state"))
            if token in _PREVIEW_QUALIFIED_TOKENS:
                return True
            if token in _PREVIEW_UNQUALIFIED_TOKENS:
                return False
    for key in (
        "qualification_state",
        "membership",
        "membership_state",
        "state",
        "device_state",
    ):
        value = obs.get(key)
        if isinstance(value, Mapping):
            value = value.get("state")
        token = _preview_token(value)
        if token in _PREVIEW_QUALIFIED_TOKENS:
            return True
        if token in _PREVIEW_UNQUALIFIED_TOKENS:
            return False
    return False


def _preview_phone_assessment(
    row: Mapping,
    sources: list[Mapping],
    phone_hosts: set[str],
) -> dict | None:
    merged: dict = {}
    for source in sources:
        _preview_merge_obs(merged, source, overwrite=True)
    _preview_merge_obs(merged, row, overwrite=False)
    endpoint = str(row.get("endpoint") or merged.get("endpoint") or "").strip()
    if endpoint:
        merged["endpoint"] = endpoint
    parsed = endpoint_host_port(endpoint)
    host = (parsed[0] if parsed else "").strip("[]").lower()
    kind = str(merged.get("kind") or row.get("kind") or "").strip().lower()
    mobile = bool(
        merged.get("mobile")
        or merged.get("phone")
        or row.get("mobile")
        or row.get("phone")
        or kind in {"phone", "unified"}
        or (host and host in {str(h).strip().lower() for h in phone_hosts})
        or is_mobile_os(merged.get("os") or merged.get("platform"))
    )
    if not mobile:
        return None
    merged["mobile"] = True
    # Gather protocol evidence from every source row with explicit source
    # priority; never let a stale cached failure override fresh mDNS/registry.
    candidates: list[Mapping | None] = []
    for source in list(sources or []) + [row]:
        if not isinstance(source, Mapping):
            continue
        source_resolved = _resolve_protocol_for_observation(source)
        if source_resolved.get("protocol_source") and source_resolved.get("status") != "unknown":
            candidates.append(
                _protocol_candidate_from_mapping(
                    {
                        **source_resolved,
                        "protocol_source": source_resolved.get("protocol_source"),
                        "fresh": source_resolved.get("fresh", False),
                    },
                    default_source=str(source_resolved.get("protocol_source") or "state"),
                    fresh=source_resolved.get("fresh", False),
                )
            )
    resolved_protocol = _resolve_protocol_evidence(
        candidates,
        expected_protocol=merged.get("expected_protocol"),
    )
    if endpoint and resolved_protocol.get("fresh") and resolved_protocol.get("compatible") is True and resolved_protocol.get("mismatch") is False:
        _clear_superseded_probe_failure(endpoint, resolved_protocol)
    _, detected, required = _preview_protocol_from_obs(
        {**merged, "protocol": resolved_protocol, "protocol_source": resolved_protocol.get("protocol_source"), "protocol_fresh": resolved_protocol.get("fresh")}
    )
    protocol = dict(resolved_protocol)
    if protocol.get("status") == "unknown":
        probe_bits = [
            merged.get(key)
            for key in (
                "probe_error",
                "protocol_error",
                "handshake_error",
                "rpc_error",
                "worker_diagnostic",
                "detail",
                "error",
            )
            if isinstance(merged.get(key), str) and str(merged.get(key)).strip()
        ]
        parsed_mismatch = _device_policy.parse_rpc_protocol_mismatch(
            "\n".join(probe_bits),
            expected_protocol=required,
        )
        if parsed_mismatch is not None:
            detected = detected or _mobile_qualification_protocol_value(
                parsed_mismatch.get("detected_protocol")
                or parsed_mismatch.get("worker_protocol")
            )
            required = required or _mobile_qualification_protocol_value(
                parsed_mismatch.get("required_protocol")
                or parsed_mismatch.get("expected_protocol")
            )
            protocol = _resolve_protocol_evidence(
                candidates
                + [
                    _make_protocol_candidate(
                        "probe_output",
                        detected,
                        mismatch=True,
                        compatible=False,
                        status="mismatch",
                        reason=parsed_mismatch.get("reason"),
                        detail=parsed_mismatch.get("detail"),
                        code="rpc_protocol_mismatch",
                        fresh=True,
                    )
                ],
                expected_protocol=required,
            )
    if detected and not protocol.get("detected"):
        protocol["detected"] = detected
        protocol["worker_protocol"] = detected
    if required and not protocol.get("required"):
        protocol["required"] = required
        protocol["expected_protocol"] = required
    merged["protocol"] = dict(protocol)
    _sanitize_obs_protocol_flags(merged, protocol)
    if protocol.get("fresh") and protocol.get("compatible") is True and protocol.get("mismatch") is False:
        merged["protocol_mismatch"] = False
        merged["rpc_compatible"] = True
        merged["protocol_status"] = "compatible"
    elif protocol.get("status") == "mismatch":
        merged["protocol_mismatch"] = True
        merged["rpc_compatible"] = False
        merged["protocol_status"] = "mismatch"
        reason = str(
            protocol.get("reason")
            or protocol.get("detail")
            or "RPC protocol mismatch"
        )
        if reason:
            merged["probe_error"] = reason
    explicit_qualified = _preview_obs_explicitly_qualified(merged)
    try:
        lifecycle = _device_policy.device_lifecycle(
            merged,
            expected_protocol=required,
            phone_hosts=phone_hosts,
        )
    except Exception:  # noqa: BLE001
        lifecycle = {}
    lifecycle = dict(lifecycle) if isinstance(lifecycle, Mapping) else {}
    lifecycle_protocol = lifecycle.get("protocol") if isinstance(lifecycle.get("protocol"), Mapping) else {}
    for key in (
        "protocol_source",
        "source",
        "fresh",
        "protocol_fresh",
        "stale",
        "observed_at",
        "protocol_observed_at",
        "age_s",
    ):
        if key in protocol and not lifecycle_protocol.get(key):
            lifecycle_protocol[key] = protocol.get(key)
    lifecycle["protocol"] = dict(lifecycle_protocol)
    lifecycle["protocol_source"] = protocol.get("protocol_source")
    lifecycle["protocol_fresh"] = bool(protocol.get("fresh"))
    lifecycle["protocol_observed_at"] = protocol.get("protocol_observed_at")
    lifecycle["protocol_status"] = protocol.get("status") or "unknown"
    mismatch = bool(
        str(protocol.get("status") or "").lower() == "mismatch"
        or protocol.get("mismatch") is True
    )
    if mismatch:
        reason = str(
            protocol.get("reason")
            or protocol.get("detail")
            or lifecycle.get("exclusion_reason")
            or "RPC protocol mismatch"
        )
        protocol.update(
            {
                "detected": detected if detected is not None else protocol.get("detected"),
                "required": required if required is not None else protocol.get("required"),
                "worker_protocol": detected if detected is not None else protocol.get("worker_protocol"),
                "expected_protocol": required if required is not None else protocol.get("expected_protocol"),
                "compatible": False,
                "mismatch": True,
                "status": "mismatch",
                "reason": reason,
                "detail": str(protocol.get("detail") or reason),
                "code": "rpc_protocol_mismatch",
            }
        )
    return {
        "mobile": True,
        "merged": merged,
        "lifecycle": lifecycle,
        "protocol": protocol,
        "detected_protocol": detected,
        "required_protocol": required,
        "protocol_source": protocol.get("protocol_source"),
        "protocol_fresh": bool(protocol.get("fresh")),
        "protocol_observed_at": protocol.get("protocol_observed_at"),
        "explicit_qualified": explicit_qualified,
        "mismatch": mismatch,
    }


def _preview_apply_protocol_fields(
    row: dict,
    assessment: Mapping,
) -> None:
    assessment_protocol = assessment.get("protocol")
    protocol = dict(assessment_protocol) if isinstance(assessment_protocol, Mapping) else {}
    row["protocol"] = protocol
    row["protocol_source"] = protocol.get("protocol_source") or assessment.get("protocol_source")
    row["protocol_fresh"] = bool(protocol.get("fresh", assessment.get("protocol_fresh")))
    row["protocol_observed_at"] = protocol.get("protocol_observed_at") or assessment.get("protocol_observed_at")
    status = (
        str(protocol.get("status") or "").strip()
        or str(assessment.get("lifecycle", {}).get("protocol_status") or "").strip()
        or str(row.get("protocol_status") or "").strip()
        or "unknown"
    )
    row["protocol_status"] = status
    if assessment.get("mismatch"):
        protocol.update(
            {
                "compatible": False,
                "mismatch": True,
                "status": "mismatch",
            }
        )
        row["protocol_mismatch"] = True
        row["rpc_compatible"] = False
    elif protocol.get("status") == "compatible":
        row["protocol_mismatch"] = False
        row["rpc_compatible"] = True
    detected = protocol.get("detected") or protocol.get("worker_protocol")
    if detected is not None:
        row["rpc_protocol"] = detected
        row["detected_protocol"] = detected
    elif protocol.get("fresh"):
        row["rpc_protocol"] = None
    required = protocol.get("required") or protocol.get("expected_protocol")
    if required is not None:
        row["expected_protocol"] = required

def _preview_apply_protocol_fields(
    row: dict,
    assessment: Mapping,
) -> None:
    existing = row.get("protocol") if isinstance(row.get("protocol"), Mapping) else {}
    protocol = _preview_merge_protocol(existing, assessment.get("protocol") or {})
    if assessment.get("mismatch"):
        protocol.update(
            {
                "compatible": False,
                "mismatch": True,
                "status": "mismatch",
            }
        )
    row["protocol"] = protocol
    status = (
        str(protocol.get("status") or "").strip()
        or str(assessment.get("lifecycle", {}).get("protocol_status") or "").strip()
        or str(row.get("protocol_status") or "").strip()
        or "unknown"
    )
    row["protocol_status"] = status
    detected = protocol.get("detected") or protocol.get("worker_protocol")
    if detected is not None:
        row["rpc_protocol"] = detected
    elif "rpc_protocol" in row and row.get("rpc_protocol") is None:
        row["rpc_protocol"] = None


def _preview_for_state(
    state: Mapping | None,
    model_id: str,
    *,
    mode: str | None = None,
    ctx: int | None = None,
    auto_distribute: bool | None = None,
) -> dict:
    state_map = state if isinstance(state, Mapping) else {}
    rpc_devices = [
        dict(row)
        for row in (state_map.get("rpc") or [])
        if isinstance(row, Mapping)
    ]
    online_value = state_map.get("online_worker_endpoints")
    if isinstance(online_value, (list, tuple, set)):
        online_endpoints = {str(ep) for ep in online_value if str(ep or "").strip()}
    else:
        online_endpoints = _online_worker_endpoints(
            list(state_map.get("machines") or []), rpc_devices
        )
        active_ctx = _verified_placement_context(state_map.get("llama"))
        if active_ctx.get("active"):
            online_endpoints |= set(active_ctx.get("endpoints") or [])
    resolved_mode = normalize_schedule_mode(
        mode if mode is not None else state_map.get("schedule_mode")
    )
    try:
        resolved_ctx = int(ctx if ctx is not None else (state_map.get("schedule_ctx") or 2048))
    except (TypeError, ValueError):
        resolved_ctx = 2048
    resolved_auto = (
        bool(auto_distribute)
        if auto_distribute is not None
        else bool(state_map.get("auto_distribute", True))
    )
    state_coordinator_memory = state_map.get("coordinator_memory")
    phone_hosts = _state_phone_hosts(state_map)
    preview = build_placement_preview(
        model_id,
        rpc_devices=rpc_devices,
        online_endpoints=online_endpoints,
        phone_hosts=phone_hosts,
        mode=resolved_mode,
        ctx=resolved_ctx,
        auto_distribute=resolved_auto,
        coordinator_memory=(
            state_coordinator_memory
            if isinstance(state_coordinator_memory, Mapping)
            else None
        ),
    )
    if isinstance(preview, dict):
        accounting = state_map.get("memory_accounting")
        evidence_index = _preview_evidence_index(state_map)
        excluded_input = [
            dict(row)
            for row in (preview.get("excluded") or [])
            if isinstance(row, Mapping)
        ]
        excluded: list[dict] = []
        for row in excluded_input:
            sources = _preview_sources_for(row, evidence_index)
            assessment = _preview_phone_assessment(row, sources, phone_hosts)
            if assessment is None:
                excluded.append(row)
                continue
            lifecycle = assessment.get("lifecycle") or {}
            mismatch = bool(assessment.get("mismatch"))
            _preview_apply_protocol_fields(row, assessment)
            code = str(row.get("code") or "").strip().lower()
            reason_text = str(
                row.get("reason") or row.get("excluded_reason") or ""
            ).strip().lower()
            generic = code in _PREVIEW_GENERIC_PHONE_CODES or (
                not code
                and reason_text
                in {
                    "",
                    "rpc qualification required",
                    "phone awaiting qualification",
                }
            )
            if mismatch:
                protocol = assessment.get("protocol") or {}
                reason = str(
                    protocol.get("reason")
                    or protocol.get("detail")
                    or lifecycle.get("exclusion_reason")
                    or "RPC protocol mismatch"
                )
                row.update(
                    {
                        "qualified": False,
                        "code": "rpc_protocol_mismatch",
                        "reason": reason,
                        "excluded_reason": reason,
                        "lifecycle_stage": "Protocol compatible",
                    }
                )
                excluded.append(row)
                continue
            if generic:
                if assessment.get("explicit_qualified") or lifecycle.get("qualified"):
                    lc_code = str(lifecycle.get("exclusion_code") or "")
                    if lifecycle.get("excluded") and lc_code not in {
                        "",
                        "phone_awaiting_qualification",
                        "rpc_unqualified",
                        "rpc_qualification_required",
                        "rpc_protocol_mismatch",
                    }:
                        reason = str(
                            lifecycle.get("exclusion_reason")
                            or "Phone awaiting qualification"
                        )
                        row.update(
                            {
                                "qualified": False,
                                "code": lc_code,
                                "reason": reason,
                                "excluded_reason": reason,
                                "lifecycle_stage": lifecycle.get("lifecycle_stage")
                                or row.get("lifecycle_stage"),
                            }
                        )
                        excluded.append(row)
                    # Else: an explicitly qualified, compatible phone is not a
                    # phone_awaiting_qualification candidate.
                    continue
                lc_code = str(lifecycle.get("exclusion_code") or "")
                lc_reason = str(lifecycle.get("exclusion_reason") or "")
                if lc_code and lc_code not in {
                    "phone_awaiting_qualification",
                    "rpc_unqualified",
                    "rpc_qualification_required",
                    "memory_not_verified",
                    "reachability_unknown",
                    "rpc_protocol_mismatch",
                }:
                    new_code = lc_code
                    new_reason = lc_reason or "Phone awaiting qualification"
                else:
                    new_code = "phone_awaiting_qualification"
                    new_reason = "Phone awaiting qualification"
                row.update(
                    {
                        "qualified": False,
                        "code": new_code,
                        "reason": new_reason,
                        "excluded_reason": new_reason,
                        "lifecycle_stage": (
                            "RPC qualified"
                            if new_code == "phone_awaiting_qualification"
                            else lifecycle.get("lifecycle_stage")
                            or row.get("lifecycle_stage")
                            or ""
                        ),
                    }
                )
            excluded.append(row)

        seen_mobile = {
            _normalized_endpoint(str(row.get("endpoint") or ""))
            for row in excluded
            if isinstance(row, Mapping)
        }
        if isinstance(accounting, Mapping):
            for candidate in accounting.get("mobile_candidates") or []:
                if not isinstance(candidate, Mapping):
                    continue
                endpoint = str(candidate.get("endpoint") or "")
                key = _normalized_endpoint(endpoint)
                if not endpoint or key in seen_mobile:
                    continue
                candidate_row = {
                    "endpoint": endpoint,
                    "kind": candidate.get("kind") or "phone",
                    "id": candidate.get("id") or "",
                    "mobile": True,
                    "phone": True,
                    "total_mib": candidate.get("total_mib")
                    if candidate.get("total_mib") is not None
                    else candidate.get("physical_total_mib"),
                    "free_mib": candidate.get("free_mib")
                    if candidate.get("free_mib") is not None
                    else candidate.get("reported_free_mib"),
                    "memory_total_mib": candidate.get("physical_total_mib"),
                    "memory_available_mib": candidate.get("reported_free_mib"),
                    "memory_source": candidate.get("memory_source"),
                    "allocatable_mib": candidate.get("allocatable_memory_mib"),
                    "allocatable_memory": candidate.get("allocatable_memory_mib"),
                    "allocatable_basis": candidate.get("allocatable_basis"),
                    "allocatable_basis_source": candidate.get("allocatable_basis_source"),
                    "physical_memory": candidate.get("physical_memory_mib"),
                    "system_available_memory": candidate.get("system_available_memory_mib"),
                    "worker_rss": candidate.get("worker_rss_mib"),
                    "worker_native_allocations": candidate.get("worker_native_allocations_mib"),
                    "worker_backend_cache": candidate.get("worker_backend_cache_mib"),
                    "telemetry_quality": candidate.get("telemetry_quality"),
                    "telemetry_quality_reason": candidate.get("telemetry_quality_reason"),
                    "observed_at": candidate.get("memory_observed_at"),
                    "deficit_mib": candidate.get("deficit_mib"),
                    "peak_worker_overhead_mib": candidate.get("peak_worker_overhead_mib"),
                    "overhead_margin_mib": candidate.get("overhead_margin_mib"),
                    "mobile_min_reserve_mib": candidate.get("mobile_min_reserve_mib"),
                    "overhead_profile_measured": candidate.get("overhead_profile_measured"),
                }
                sources = _preview_sources_for(candidate_row, evidence_index)
                assessment = _preview_phone_assessment(
                    candidate_row, sources, phone_hosts
                )
                if assessment is None:
                    seen_mobile.add(key)
                    continue
                lifecycle = assessment.get("lifecycle") or {}
                mismatch = bool(assessment.get("mismatch"))
                protocol = dict(assessment.get("protocol") or {})
                detected = assessment.get("detected_protocol") or protocol.get(
                    "detected"
                )
                if mismatch:
                    reason = str(
                        protocol.get("reason")
                        or protocol.get("detail")
                        or lifecycle.get("exclusion_reason")
                        or "RPC protocol mismatch"
                    )
                    out = {
                        "endpoint": endpoint,
                        "kind": candidate.get("kind") or "phone",
                        "id": candidate.get("id") or "",
                        "mobile": True,
                        "candidate": True,
                        "qualified": False,
                        "participation": "Excluded",
                        "lifecycle_stage": "Protocol compatible",
                        "code": "rpc_protocol_mismatch",
                        "reason": reason,
                        "excluded_reason": reason,
                        "protocol": {
                            **protocol,
                            "compatible": False,
                            "mismatch": True,
                            "status": "mismatch",
                            "reason": reason,
                            "detail": protocol.get("detail") or reason,
                        },
                        "protocol_status": "mismatch",
                        "protocol_source": protocol.get("protocol_source") or protocol.get("source"),
                        "protocol_fresh": protocol.get("fresh"),
                        "protocol_observed_at": protocol.get("protocol_observed_at") or protocol.get("observed_at"),
                    }
                    if detected is not None:
                        out["rpc_protocol"] = detected
                    if protocol.get("required") is not None:
                        out["expected_protocol"] = protocol.get("required")
                    excluded.append(out)
                    seen_mobile.add(key)
                    continue
                if assessment.get("explicit_qualified") or lifecycle.get("qualified"):
                    # Qualified phones belong to deployable capacity only while
                    # the mobile RPC gate is enabled. While paused by policy,
                    # surface an explicit exclusion instead of an "awaiting
                    # qualification" or protocol-mismatch claim.
                    if not mobile_rpc_policy.mobile_rpc_enabled():
                        code, reason = mobile_rpc_policy.mobile_placement_disabled_reason()
                        code = code or mobile_rpc_policy.MOBILE_RPC_DISABLED_CODE
                        reason = reason or mobile_rpc_policy.MOBILE_RPC_DISABLED_REASON
                        policy_meta = mobile_rpc_policy.policy_metadata()
                        out = {
                            "endpoint": endpoint,
                            "kind": candidate.get("kind") or "phone",
                            "id": candidate.get("id") or "",
                            "mobile": True,
                            "phone": True,
                            "candidate": True,
                            "qualified": True,
                            "participation": "Excluded",
                            "lifecycle_stage": "RPC qualified",
                            "code": code,
                            "reason": reason,
                            "excluded_reason": reason,
                            "protocol": protocol,
                            "protocol_status": str(protocol.get("status") or "unknown"),
                            "protocol_source": protocol.get("protocol_source") or protocol.get("source"),
                            "protocol_fresh": protocol.get("fresh"),
                            "protocol_observed_at": protocol.get("protocol_observed_at") or protocol.get("observed_at"),
                            "memory_basis_mib": candidate.get("memory_basis_mib"),
                            "memory_basis_source": candidate.get("memory_basis_source"),
                            "allocatable_memory": candidate.get("allocatable_memory_mib"),
                            "physical_memory": candidate.get("physical_memory_mib"),
                            "system_available_memory": candidate.get("system_available_memory_mib"),
                            "telemetry_quality": candidate.get("telemetry_quality"),
                            "observed_at": candidate.get("memory_observed_at"),
                            "usable_mib": candidate.get("allocatable_mib"),
                            "deficit_mib": candidate.get("deficit_mib"),
                            "mobile_worker_overhead_mib": 0.0,
                            "mobile_worker_overhead_source": policy_meta.get(
                                "overhead_source"
                            ),
                            "peak_worker_overhead_mib": candidate.get("peak_worker_overhead_mib"),
                            "overhead_profile_measured": candidate.get("overhead_profile_measured"),
                        }
                        if detected is not None:
                            out["rpc_protocol"] = detected
                        excluded.append(out)
                        seen_mobile.add(key)
                        continue
                    seen_mobile.add(key)
                    continue
                lc_code = str(lifecycle.get("exclusion_code") or "")
                lc_reason = str(lifecycle.get("exclusion_reason") or "")
                if lc_code and lc_code not in {
                    "phone_awaiting_qualification",
                    "rpc_unqualified",
                    "rpc_qualification_required",
                    "memory_not_verified",
                    "reachability_unknown",
                    "rpc_protocol_mismatch",
                }:
                    new_code = lc_code
                    new_reason = lc_reason or "Phone awaiting qualification"
                else:
                    new_code = "phone_awaiting_qualification"
                    new_reason = "Phone awaiting qualification"
                out = {
                    "endpoint": endpoint,
                    "kind": candidate.get("kind") or "phone",
                    "id": candidate.get("id") or "",
                    "mobile": True,
                    "candidate": True,
                    "qualified": False,
                    "participation": "Excluded",
                    "lifecycle_stage": (
                        "RPC qualified"
                        if new_code == "phone_awaiting_qualification"
                        else lifecycle.get("lifecycle_stage") or "Available"
                    ),
                    "code": new_code,
                    "reason": new_reason,
                    "excluded_reason": new_reason,
                    "protocol": protocol,
                    "protocol_status": str(protocol.get("status") or "unknown"),
                    "protocol_source": protocol.get("protocol_source") or protocol.get("source"),
                    "protocol_fresh": protocol.get("fresh"),
                    "protocol_observed_at": protocol.get("protocol_observed_at") or protocol.get("observed_at"),
                }
                if detected is not None:
                    out["rpc_protocol"] = detected
                if protocol.get("required") is not None:
                    out["expected_protocol"] = protocol.get("required")
                excluded.append(out)
                seen_mobile.add(key)
        preview["excluded"] = excluded
        if isinstance(preview.get("plan"), dict) and isinstance(
            preview["plan"].get("excluded"), list
        ):
            preview["plan"] = dict(preview["plan"])
            preview["plan"]["excluded"] = excluded
        preview = _enrich_preview_capacity(preview, accounting) or preview
    return preview


def _query_params(raw_path: str) -> dict[str, str]:
    raw = str(raw_path or "")
    query = raw.split("?", 1)[1] if "?" in raw else ""
    params: dict[str, str] = {}
    for key, values in urllib.parse.parse_qs(query, keep_blank_values=True).items():
        if values:
            params[key] = values[-1]
    return params


def _parse_bool_flag(value: object, default: bool = False) -> bool:
    if value is None or value == "":
        return bool(default)
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _history_recent(limit: int = 50) -> list[dict]:
    try:
        return DEPLOYMENT_HISTORY.recent(limit=limit)
    except Exception:  # noqa: BLE001 - history must never break state rendering
        return []


_HISTORY_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,200}$")


def _history_filter_params(params: Mapping[str, str]) -> dict:
    """Extract validated-looking filter values for history list/export."""
    date = str(params.get("date") or "").strip()
    date_from = str(params.get("date_from") or "").strip() or date or None
    date_to = str(params.get("date_to") or "").strip() or date or None
    model = str(params.get("model") or "").strip() or None
    status = str(params.get("status") or "").strip() or None
    return {
        "model": model,
        "status": status,
        "date_from": date_from,
        "date_to": date_to,
    }


def _deployment_history_list_payload(params: Mapping[str, str]) -> dict:
    raw_limit = str(params.get("limit", "25") or "25").strip()
    raw_offset = str(params.get("offset", "0") or "0").strip()
    try:
        limit = int(raw_limit)
        offset = int(raw_offset)
    except (TypeError, ValueError) as exc:
        raise ValueError("limit and offset must be integers") from exc
    if limit < 1:
        raise ValueError("limit must be at least 1")
    if offset < 0:
        raise ValueError("offset must be non-negative")
    limit = min(100, limit)
    filters = _history_filter_params(params)
    result = DEPLOYMENT_HISTORY.query(
        limit=limit,
        offset=offset,
        model=filters["model"],
        status=filters["status"],
        date_from=filters["date_from"],
        date_to=filters["date_to"],
    )
    return {
        "ok": True,
        "schema_version": 1,
        "items": [
            dashboard_presentation.history_summary(record)
            for record in result.get("items") or []
        ],
        "total": int(result.get("total") or 0),
        "limit": int(result.get("limit") or limit),
        "offset": int(result.get("offset") or offset),
        "has_more": bool(result.get("has_more")),
        "filters": filters,
    }


def _deployment_history_export_payload(params: Mapping[str, str]) -> dict:
    filters = _history_filter_params(params)
    records = DEPLOYMENT_HISTORY.export_records(
        model=filters["model"],
        status=filters["status"],
        date_from=filters["date_from"],
        date_to=filters["date_to"],
    )
    return dashboard_presentation.history_export_payload(records, filters=filters)


def _deployment_history_detail_id(path: str) -> str | None:
    prefix = "/api/deployment-history/"
    if not path.startswith(prefix):
        return None
    raw = urllib.parse.unquote(path[len(prefix):])
    if not raw or "/" in raw or "\\" in raw or ".." in raw or "\x00" in raw:
        return None
    if not _HISTORY_ID_RE.fullmatch(raw):
        return None
    return raw


def _history_start(
    request_id: str | None,
    *,
    model: str,
    mode: str | None = None,
    ctx: int | None = None,
    fingerprint: str | None = None,
) -> None:
    if not request_id:
        return
    try:
        DEPLOYMENT_HISTORY.start(
            request_id,
            model=model,
            mode=mode,
            ctx=ctx,
            fingerprint=fingerprint,
        )
    except Exception:  # noqa: BLE001 - deployment must not fail on history I/O
        pass


def _history_update(request_id: str | None, **fields) -> None:
    if not request_id:
        return
    try:
        DEPLOYMENT_HISTORY.update(request_id, **fields)
    except Exception:  # noqa: BLE001
        pass


def _history_finish(
    request_id: str | None,
    status: str,
    *,
    message: str | None = None,
    error: str | None = None,
    hint: str | None = None,
    placement_verification=None,
    **extra,
) -> None:
    if not request_id:
        return
    try:
        DEPLOYMENT_HISTORY.finish(
            request_id,
            status,
            message=message,
            error=error,
            hint=hint,
            placement_verification=placement_verification,
            **extra,
        )
    except Exception:  # noqa: BLE001
        pass


def _current_host_memory_samples() -> dict:
    """Return host memory cap samples matching the latest preview snapshot."""
    with _lock:
        state = _cache.get("state")
    if isinstance(state, Mapping):
        host_memory = state.get("host_memory")
        if isinstance(host_memory, Mapping):
            samples = host_memory.get("samples")
            if isinstance(samples, Mapping) and samples:
                return {
                    str(key): dict(value)
                    for key, value in samples.items()
                    if isinstance(value, Mapping)
                }
    try:
        peers = cluster_peers(probe_lan=False)
        registry_rows = _registry_rows()
        total, free = memory_status()
        srv = server_stats()
        return _host_memory_samples(
            peers,
            registry_rows,
            local_total=total,
            local_free=free,
            local_observed_at=_iso_timestamp(time.time()),
            srv=srv,
        )
    except Exception:  # noqa: BLE001 - launch still runs admission on reported memory
        return {}


def _reconcile_launch_devices(devices: list[dict], phone_hosts: set[str] | None = None) -> list[dict]:
    rows = [dict(row) for row in devices if isinstance(row, Mapping)]
    samples = _current_host_memory_samples()
    if samples:
        rows, _meta = apply_host_memory_caps(rows, samples, phone_hosts=phone_hosts)
    _correct_pool_kinds_in_rows(rows)
    effective_phone_hosts = set(phone_hosts or set())
    if phone_hosts is None:
        with _lock:
            effective_phone_hosts |= {
                str(value).strip()
                for value in (_cache.get("phone_hosts") or set())
                if str(value or "").strip()
            }
    mdns_by_ip: dict[str, dict] = {}
    try:
        for mdns_row in _mdns_rows_snapshot():
            if not isinstance(mdns_row, Mapping):
                continue
            ip = str(mdns_row.get("ip") or "").strip()
            if ip:
                mdns_by_ip[ip] = dict(mdns_row)
                if phone_hosts is None:
                    effective_phone_hosts.add(ip)
    except Exception:  # noqa: BLE001 - launch annotation must not fail on cache
        mdns_by_ip = {}
    try:
        registry_rows = _registry_rows()
    except Exception:  # noqa: BLE001
        registry_rows = []
    if phone_hosts is None:
        cached_state = _cache.get("state")
        if isinstance(cached_state, Mapping):
            effective_phone_hosts |= _state_phone_hosts(cached_state)
        with _lock:
            live_rows = list(_cache.get("live") or [])
        for row in live_rows:
            if not isinstance(row, Mapping):
                continue
            if row.get("mobile") or is_mobile_os(row.get("os")):
                ip = str(row.get("ip") or "").strip()
                if ip:
                    effective_phone_hosts.add(ip)
    rows = _annotate_rpc_device_qualification(
        rows,
        phone_hosts=effective_phone_hosts,
        mdns_by_ip=mdns_by_ip,
        registry_rows=registry_rows,
        failures=_rpc_probe_failures_snapshot(),
    )
    return rows


def _enrich_preview_capacity(
    preview: Mapping | None,
    memory_accounting: Mapping | None,
) -> dict | None:
    if not isinstance(preview, Mapping):
        return preview if preview is None else dict(preview)
    result = dict(preview)
    capacity = dict(result.get("capacity") or {}) if isinstance(result.get("capacity"), Mapping) else {}
    accounting = memory_accounting if isinstance(memory_accounting, Mapping) else {}
    if accounting:
        for key in (
            "physical_total_mib",
            "reported_free_mib",
            "allocatable_mib",
            "deployable_count",
            "excluded_count",
            "mobile_candidate_count",
            "safety_reserve_mib",
            "kv_reserve_mib",
            "compute_buffers_mib",
            "rpc_overhead_mib",
            "mobile_worker_overhead_mib",
            "mobile_rpc_policy",
            "memory_sources",
        ):
            value = accounting.get(key)
            if value is not None:
                capacity[f"cluster_{key}" if key in {"allocatable_mib", "reported_free_mib"} else key] = value
    result["capacity"] = capacity
    return result


def _preview_compat_payload(
    preview: Mapping | None,
    state: Mapping | None = None,
) -> dict:
    preview_map = dict(preview) if isinstance(preview, Mapping) else {}
    state_map = dict(state) if isinstance(state, Mapping) else {}
    plan = preview_map.get("plan")
    if not isinstance(plan, dict):
        plan = state_map.get("schedule_plan")
    model_info = preview_map.get("model") if isinstance(preview_map.get("model"), Mapping) else {}
    model_id = (
        model_info.get("model_id")
        or model_info.get("id")
        or preview_map.get("model_id")
        or state_map.get("schedule_model")
        or ""
    )
    capacity = preview_map.get("capacity") if isinstance(preview_map.get("capacity"), Mapping) else {}
    ok = bool(preview_map.get("ok")) and bool(isinstance(plan, dict) and plan.get("ok"))
    payload = dict(preview_map)
    payload.update(
        {
            "ok": ok,
            "mode": preview_map.get("mode") or state_map.get("schedule_mode") or "fastest",
            "model": str(model_id or ""),
            "plan": plan if isinstance(plan, dict) else None,
            "excluded_devices": list(
                preview_map.get("excluded")
                or (plan or {}).get("excluded")
                or state_map.get("excluded_devices")
                or []
            ),
            "memory_total_free_bytes": state_map.get("memory_total_free_bytes"),
            "memory_online_workers_bytes": state_map.get("memory_online_workers_bytes"),
            "memory_available_for_model_bytes": state_map.get("memory_available_for_model_bytes"),
            "layer_note": state_map.get("layer_note") or "",
            "error": preview_map.get("error")
            or (plan or {}).get("error")
            or (capacity.get("message") if not ok else None),
            "capacity": dict(capacity) if capacity else None,
        }
    )
    return payload


def _preview_request_params(
    raw: Mapping | None,
    *,
    fallback_model: str = "",
    fallback_mode: str = "fastest",
    fallback_ctx: int = 2048,
    fallback_auto: bool = True,
) -> tuple[str, str, int, bool]:
    body = raw if isinstance(raw, Mapping) else {}
    model = body.get("model")
    model_id = str(model).strip() if isinstance(model, str) else ""
    if not model_id:
        model_id = str(fallback_model or "").strip()
    mode = normalize_schedule_mode(
        str(body.get("mode") or body.get("schedule_mode") or fallback_mode or "fastest")
    )
    raw_ctx = body.get("ctx", body.get("context"))
    if raw_ctx is None or raw_ctx == "":
        ctx = int(fallback_ctx or 2048)
    else:
        try:
            ctx = int(raw_ctx)
        except (TypeError, ValueError) as exc:
            raise ValueError("Context must be a number.") from exc
    auto_value = body.get("auto_distribute")
    if auto_value is None:
        auto = bool(fallback_auto)
    else:
        auto = _parse_bool_flag(auto_value, fallback_auto)
    return model_id, mode, ctx, auto


def _model_size_mib(model_id: str) -> float | None:
    """Resolve catalog/disk size for a GGUF id; None if unknown / unset."""
    text = (model_id or "").strip()
    if not text:
        return None
    for row in list_gguf_models():
        if text in {row.get("id"), row.get("filename"), row.get("name"), row.get("path")}:
            size = row.get("size_bytes")
            if size:
                return float(size) / (1024 * 1024)
    path = Path(text)
    if path.is_file():
        return path.stat().st_size / (1024 * 1024)
    return None


def _actual_shares_by_endpoint(llama: dict) -> dict[str, dict]:
    """Map persistent device identity (and single-device endpoint) -> actual share.

    Actual allocation rows are matched to predicted slots by placement_index,
    persistent device_key, or endpoint-scoped runtime id.  Multiple devices on
    one endpoint never overwrite each other; a legacy endpoint alias is only
    emitted when the endpoint has exactly one actual device.
    """
    if not isinstance(llama, dict):
        return {}
    actual = llama.get("actual") or llama.get("actual_allocation")
    placement = llama.get("placement") if isinstance(llama.get("placement"), dict) else {}
    predicted = [
        dict(row)
        for row in (placement.get("predicted_devices") or placement.get("devices") or [])
        if isinstance(row, Mapping)
    ]
    out: dict[str, dict] = {}
    entries: list[tuple[dict, str | None, int | None]] = []
    if isinstance(actual, dict) and actual.get("devices"):
        devices = [dict(d) for d in actual["devices"] if isinstance(d, Mapping)]
        total_layers = sum(int(d.get("layers") or 0) for d in devices) or 0
        pred_by_persistent: dict[str, int] = {}
        pred_by_placement: dict[int, int] = {}
        pred_by_endpoint_id: dict[tuple[str, str], int] = {}
        pred_by_id: dict[str, list[int]] = {}
        for index, pred in enumerate(predicted):
            for key in _device_persistent_keys(pred):
                pred_by_persistent.setdefault(key, index)
            pidx_raw = pred.get("placement_index")
            if isinstance(pidx_raw, int) and not isinstance(pidx_raw, bool):
                pred_by_placement.setdefault(pidx_raw, index)
            endpoint = _normalized_endpoint(str(pred.get("endpoint") or ""))
            rid = str(pred.get("id") or pred.get("probe_id") or "").strip()
            if endpoint and rid:
                pred_by_endpoint_id.setdefault((endpoint, rid), index)
            if rid:
                pred_by_id.setdefault(rid, []).append(index)
        used_pred: set[int] = set()
        for index, device in enumerate(devices):
            pred_index: int | None = None
            device_placement = device.get("placement_index")
            if isinstance(device_placement, int) and not isinstance(device_placement, bool):
                if 0 <= device_placement < len(predicted) and device_placement not in used_pred:
                    pred_index = device_placement
                elif device_placement in pred_by_placement and pred_by_placement[device_placement] not in used_pred:
                    pred_index = pred_by_placement[device_placement]
            if pred_index is None:
                for key in _device_persistent_keys(device):
                    candidate = pred_by_persistent.get(key)
                    if candidate is not None and candidate not in used_pred:
                        pred_index = candidate
                        break
            endpoint = _normalized_endpoint(str(device.get("endpoint") or ""))
            runtime_id = str(device.get("id") or device.get("probe_id") or "").strip()
            if pred_index is None and endpoint and runtime_id:
                candidate = pred_by_endpoint_id.get((endpoint, runtime_id))
                if candidate is not None and candidate not in used_pred:
                    pred_index = candidate
            if pred_index is None and runtime_id:
                candidates = pred_by_id.get(runtime_id) or []
                if len(candidates) == 1 and candidates[0] not in used_pred:
                    pred_index = candidates[0]
            if pred_index is None and index < len(predicted) and index not in used_pred:
                pred_index = index
            if pred_index is not None:
                used_pred.add(pred_index)
                pred = predicted[pred_index] if 0 <= pred_index < len(predicted) else {}
            else:
                pred = {}
            endpoint = str(pred.get("endpoint") or device.get("endpoint") or "")
            if not endpoint:
                continue
            layers = device.get("layers")
            share = None
            if layers is not None and total_layers > 0:
                share = float(layers) / float(total_layers)
            elif device.get("share") is not None:
                share = float(device["share"])
            kind = pred.get("kind") or device.get("kind") or ""
            persistent_key = None
            for key in list(_device_persistent_keys(pred)) + list(_device_persistent_keys(device)):
                if key:
                    persistent_key = key
                    break
            placement_index = pred.get("placement_index")
            if not isinstance(placement_index, int) or isinstance(placement_index, bool):
                placement_index = device_placement if isinstance(device_placement, int) and not isinstance(device_placement, bool) else (
                    pred_index if pred_index is not None else index
                )
            entry = {
                "share": share,
                "split": device.get("split"),
                "layers": layers,
                "kind": kind,
                "name": LAYER_NAMES.get(kind, kind or "device"),
                "endpoint": endpoint,
                "device_key": persistent_key,
                "placement_index": placement_index,
            }
            if persistent_key:
                out[persistent_key] = entry
            if placement_index is not None:
                out[f"placement:{placement_index}"] = entry
            entries.append((entry, persistent_key, placement_index))
        endpoint_entries: dict[str, list[dict]] = {}
        for entry, _key, _pidx in entries:
            endpoint = _normalized_endpoint(str(entry.get("endpoint") or ""))
            if endpoint:
                endpoint_entries.setdefault(endpoint, []).append(entry)
        for endpoint, rows in endpoint_entries.items():
            if len(rows) == 1:
                out[endpoint] = rows[0]
        return out
    # No parsed actual yet — do not treat predicted placement as actual.
    return out


def _lookup_actual_for_part(
    actual_map: Mapping | None,
    part: Mapping,
    part_index: int,
) -> dict | None:
    if not isinstance(actual_map, Mapping):
        return None
    candidates: list[str] = []
    for key in _device_persistent_keys(part):
        if key not in candidates:
            candidates.append(key)
    placement_index = part.get("placement_index")
    if isinstance(placement_index, int) and not isinstance(placement_index, bool):
        candidates.append(f"placement:{placement_index}")
    endpoint = str(part.get("endpoint") or "")
    if endpoint:
        candidates.append(endpoint)
    for key in candidates:
        value = actual_map.get(key)
        if isinstance(value, Mapping):
            return dict(value)
    placement_key = f"placement:{part_index}"
    if placement_key in actual_map and isinstance(actual_map[placement_key], Mapping):
        return dict(actual_map[placement_key])
    return None


def attach_layer_allocation(
    item: dict,
    parts: list[dict],
    *,
    actual_by_endpoint: dict[str, dict] | None = None,
) -> None:
    """Attach predicted (and optional actual) layer shares only for online workers."""
    item["layer_share"] = None
    item["layer_parts"] = []
    item["layer_predicted"] = None
    item["layer_actual"] = None
    item["layer_actual_parts"] = []
    if item.get("worker") != "up":
        return
    if parts:
        predicted = sum(part.get("share") or 0 for part in parts)
        item["layer_share"] = predicted
        item["layer_predicted"] = predicted
        item["layer_parts"] = [
            {
                "name": LAYER_NAMES.get(part.get("kind") or "", part.get("kind") or "device"),
                "kind": part.get("kind"),
                "endpoint": part.get("endpoint"),
                "id": part.get("id"),
                "device_key": (
                    part.get("device_key")
                    or part.get("persistent_device_key")
                    or part.get("backend_id")
                ),
                "placement_index": part.get("placement_index"),
                "total_mib": part.get("total_mib"),
                "share": part.get("share"),
                "layers": part.get("layers"),
                "planned_layers": part.get("planned_layers", part.get("layers")),
                "actual_layers": part.get("actual_layers"),
                "layer_range": part.get("layer_range"),
                "memory_used_mib": part.get("memory_used_mib", part.get("estimated_weight_mib")),
                "memory_available_mib": part.get("memory_available_mib", part.get("usable_mib")),
                "protocol": dict(part.get("protocol") or {}),
                "protocol_status": part.get("protocol_status"),
                "qualified": part.get("qualified"),
                "participation": part.get("participation"),
                "exclusion_reason": part.get("exclusion_reason", ""),
                "predicted": True,
            }
            for part in parts
        ]
    actual_parts = []
    actual_total = 0.0
    for part_index, part in enumerate(parts or []):
        actual = _lookup_actual_for_part(actual_by_endpoint, part, part_index)
        if not actual or actual.get("share") is None:
            continue
        share = float(actual["share"])
        actual_total += share
        actual_parts.append(
            {
                "name": actual.get("name") or LAYER_NAMES.get(part.get("kind") or "", part.get("kind") or ""),
                "kind": actual.get("kind") or part.get("kind"),
                "endpoint": actual.get("endpoint") or part.get("endpoint"),
                "id": part.get("id") or actual.get("id"),
                "device_key": part.get("device_key") or actual.get("device_key"),
                "placement_index": part.get("placement_index", actual.get("placement_index")),
                "share": share,
                "layers": actual.get("layers"),
                "actual_layers": actual.get("layers"),
                "planned_layers": part.get("layers"),
                "memory_used_mib": part.get("estimated_weight_mib"),
                "memory_available_mib": part.get("usable_mib"),
                "protocol": dict(part.get("protocol") or {}),
                "protocol_status": part.get("protocol_status"),
                "qualified": part.get("qualified"),
                "participation": actual.get("participation") or part.get("participation"),
                "predicted": False,
            }
        )
    # Also match by peer endpoints when predicted parts are empty but actual exists
    if not actual_parts and actual_by_endpoint:
        seen_actual: set[tuple] = set()
        for key, actual in actual_by_endpoint.items():
            if not isinstance(actual, Mapping):
                continue
            if key.startswith("placement:"):
                continue
            endpoint = str(actual.get("endpoint") or key)
            actual_identity = (
                endpoint,
                actual.get("device_key"),
                actual.get("placement_index"),
                actual.get("layers"),
                actual.get("share"),
            )
            if actual_identity in seen_actual:
                continue
            seen_actual.add(actual_identity)
            host = endpoint.rsplit(":", 1)[0]
            peer_ip = item.get("ip")
            named = LAYER_ENDPOINTS.get(item.get("name") or "", "")
            local_ok = (
                (PC_NAME and item.get("name") == PC_NAME and host in {"127.0.0.1", "localhost"})
                or (SERVER_NAME and item.get("name") == SERVER_NAME and host in {"127.0.0.1", "localhost", SERVER_PROBE_HOST or ""})
            )
            if (
                endpoint == named
                or key == named
                or host == peer_ip
                or local_ok
                or _normalized_endpoint(key) == _normalized_endpoint(named)
            ):
                if actual.get("share") is None:
                    continue
                share = float(actual["share"])
                actual_total += share
                actual_parts.append(
                    {
                        "name": actual.get("name") or "device",
                        "kind": actual.get("kind"),
                        "endpoint": endpoint,
                        "device_key": actual.get("device_key"),
                        "placement_index": actual.get("placement_index"),
                        "share": share,
                        "layers": actual.get("layers"),
                        "predicted": False,
                    }
                )
    if actual_parts:
        item["layer_actual"] = actual_total
        item["layer_actual_parts"] = actual_parts


def parts_for_peer(peer: dict, split_by_endpoint: dict[str, list[dict]]) -> list[dict]:
    keys = set()
    named = LAYER_ENDPOINTS.get(peer["name"], "")
    if named:
        keys.add(named)
    for endpoint in split_by_endpoint:
        host = endpoint.rsplit(":", 1)[0]
        if host == peer["ip"]:
            keys.add(endpoint)
        if SERVER_NAME and peer["name"] == SERVER_NAME and host in {"127.0.0.1", "localhost"}:
            keys.add(endpoint)
    parts = []
    seen = set()
    for key in keys:
        for dev in split_by_endpoint.get(key, []):
            ident = (dev.get("id"), dev.get("endpoint"), dev.get("kind"), dev.get("total_mib"))
            if ident in seen:
                continue
            seen.add(ident)
            parts.append(dev)
    return parts


def _active_planned_parts_for_machine(
    item: Mapping,
    selected_rows: list[dict],
    total_layers: int,
) -> list[dict]:
    """Selected active-placement device rows mapped onto one machine."""
    devices = [d for d in (item.get("devices") or []) if isinstance(d, Mapping)]
    parts: list[dict] = []
    seen_selected: set[int] = set()
    for dev in devices:
        match_index = None
        for index, row in enumerate(selected_rows):
            if index in seen_selected:
                continue
            if _device_rows_match(dev, row):
                match_index = index
                break
        if match_index is None:
            continue
        seen_selected.add(match_index)
        row = selected_rows[match_index]
        part = dict(row)
        for key in ("endpoint", "id", "device_key", "kind"):
            if not part.get(key) and dev.get(key) is not None:
                part[key] = dev.get(key)
        if item.get("mobile"):
            device_kind = str(dev.get("kind") or "").strip().lower()
            part["kind"] = device_kind if device_kind in {"phone", "unified"} else "phone"
        layers = part.get("layers")
        if layers is None:
            layers = part.get("planned_layers")
        planned = part.get("planned_layers", layers)
        part["layers"] = layers
        part["planned_layers"] = planned
        share = part.get("share")
        if share is None:
            try:
                share = (float(layers or 0) / float(total_layers)) if total_layers else 0.0
            except (TypeError, ValueError):
                share = 0.0
        part["share"] = float(share or 0)
        # Active placement layers are planned configuration, not observed
        # runtime layers; only actual allocation evidence may populate
        # layer_actual_parts/actual_layers.
        part["actual_layers"] = None
        part.setdefault("memory_used_mib", part.get("estimated_weight_mib"))
        part.setdefault("memory_available_mib", part.get("usable_mib"))
        parts.append(part)
    return parts


def _finalize_machine_device_layers(
    item: dict,
    *,
    active: bool,
    selected_rows: list[dict],
) -> None:
    """Align layer_parts selected-only metadata with full device inventory.

    ``layer_parts`` stays limited to selected planned parts.  Every hardware
    device row carries its own selected/standby status and planned/actual layer
    fields (unselected inventory gets planned 0 / actual null).
    """
    layer_parts = [p for p in (item.get("layer_parts") or []) if isinstance(p, dict)]
    devices = [d for d in (item.get("devices") or []) if isinstance(d, dict)]
    matched_devices: set[int] = set()
    for part in layer_parts:
        device_index = None
        for index, device in enumerate(devices):
            if index in matched_devices:
                continue
            if _device_rows_match(part, device):
                device_index = index
                break
        selected_active = bool(active)
        flags = _device_selection_fields(selected_active, active)
        part.update(flags)
        planned = part.get("planned_layers", part.get("layers"))
        if active and not selected_active:
            planned = 0
        part["planned_layers"] = planned
        part["actual_layers"] = part.get("actual_layers")
        if active:
            part["participation"] = "Serving" if selected_active else "Standby"
            part["exclusion_reason"] = "" if selected_active else "Not selected in active placement"
            part["excluded"] = not selected_active
        if device_index is not None:
            matched_devices.add(device_index)
            device = devices[device_index]
            for key in ("endpoint", "kind", "device_key", "id"):
                if not part.get(key) and device.get(key) is not None:
                    part[key] = device.get(key)
            device.update(flags)
            device["planned_layers"] = part.get("planned_layers")
            device["layers"] = part.get("layers")
            device["actual_layers"] = part.get("actual_layers")
            device["layer_range"] = part.get("layer_range")
            device["excluded"] = not selected_active if active else device.get("excluded")
            if active:
                device["exclusion_code"] = "" if selected_active else "not_selected"
                device["exclusion_reason"] = "" if selected_active else "Not selected in active placement"
    for index, device in enumerate(devices):
        if index in matched_devices:
            continue
        selected = bool(active and _device_matches_any(device, selected_rows))
        flags = _device_selection_fields(selected, active)
        device.update(flags)
        matched_selected = None
        if selected:
            for row in selected_rows:
                if _device_rows_match(device, row):
                    matched_selected = row
                    break
        if selected and matched_selected is not None:
            layers = matched_selected.get("layers", matched_selected.get("planned_layers"))
            planned = matched_selected.get("planned_layers", layers)
        else:
            layers = 0
            planned = 0
        device["layers"] = layers
        device["planned_layers"] = planned
        device["actual_layers"] = None
        device["layer_range"] = None
        if active:
            device["excluded"] = not selected
            device["exclusion_code"] = "" if selected else "not_selected"
            device["exclusion_reason"] = "" if selected else "Not selected in active placement"
    item["devices"] = devices
    item["layer_parts"] = layer_parts


def _device_state_inventory(item: Mapping) -> list[dict]:
    """Per-device selected/serving/planned summary for device_state."""
    devices = [d for d in (item.get("devices") or []) if isinstance(d, Mapping)]
    parts = [p for p in (item.get("layer_parts") or []) if isinstance(p, Mapping)]
    out: list[dict] = []
    for device in devices:
        part = next((p for p in parts if _device_rows_match(p, device)), None)
        kind = device.get("kind") or (part or {}).get("kind")
        total = device.get("total")
        free = device.get("free")
        try:
            total_mib = float(total) / (1024.0 * 1024.0) if total is not None else device.get("total_mib")
        except (TypeError, ValueError):
            total_mib = device.get("total_mib")
        try:
            free_mib = float(free) / (1024.0 * 1024.0) if free is not None else device.get("free_mib")
        except (TypeError, ValueError):
            free_mib = device.get("free_mib")
        summary = {
            "endpoint": device.get("endpoint"),
            "id": device.get("id"),
            "device_key": device.get("device_key"),
            "kind": kind,
            "name": (part or {}).get("name") or LAYER_NAMES.get(str(kind or ""), kind),
            "total_mib": total_mib,
            "free_mib": free_mib,
            "selected": bool(device.get("selected")),
            "active_placement": bool(device.get("active_placement")),
            "serving": bool(device.get("serving")),
            "standby": bool(device.get("standby")),
            "not_selected": bool(device.get("not_selected")),
            "selection_state": device.get("selection_state"),
            "planned_layers": (
                part.get("planned_layers", part.get("layers"))
                if part is not None
                else device.get("planned_layers")
            ),
            "layers": part.get("layers") if part is not None else device.get("layers"),
            "actual_layers": part.get("actual_layers") if part is not None else device.get("actual_layers"),
            "layer_range": part.get("layer_range") if part is not None else device.get("layer_range"),
            "exclusion_code": device.get("exclusion_code"),
            "exclusion_reason": device.get("exclusion_reason") or (part or {}).get("exclusion_reason"),
            "observation_source": device.get("observation_source"),
            "provenance": device.get("provenance"),
            "observed_at": device.get("observed_at"),
            "memory_source": device.get("memory_source") or item.get("memory_source"),
            "allocatable_mib": device.get("allocatable_mib"),
            "allocatable_mib_source": device.get("allocatable_mib_source"),
            "allocatable_memory": device.get("allocatable_memory") or item.get("allocatable_memory"),
            "physical_memory": device.get("physical_memory") or item.get("physical_memory"),
            "system_available_memory": device.get("system_available_memory") or item.get("system_available_memory"),
            "worker_rss": device.get("worker_rss") or item.get("worker_rss"),
            "worker_native_allocations": device.get("worker_native_allocations") or item.get("worker_native_allocations"),
            "worker_backend_cache": device.get("worker_backend_cache") or item.get("worker_backend_cache"),
            "telemetry_quality": device.get("telemetry_quality") or item.get("telemetry_quality"),
            "observed_at": device.get("observed_at") or item.get("observed_at"),
            "memory_contract": device.get("memory_contract") or item.get("memory_contract"),
        }
        out.append(summary)
    return out


def apply_extra_memory(item: dict, devs: list[dict]) -> None:
    """RAM is the large buffer. A small buffer is an accelerator."""
    big = [dev for dev in devs if dev["total_mib"] >= 8000]
    small = [dev for dev in devs if dev["total_mib"] < 8000]
    if big:
        item["ram_total"] = sum(device_bytes(dev)[0] for dev in big)
        item["ram_free"] = sum(device_bytes(dev)[1] for dev in big)
    elif small:
        item["ram_total"] = sum(device_bytes(dev)[0] for dev in small)
        item["ram_free"] = sum(device_bytes(dev)[1] for dev in small)
        item["gpu_only"] = True
    if small:
        item["gpus"] = [
            {"name": "GPU", "total": device_bytes(dev)[0], "free": device_bytes(dev)[1]}
            for dev in small
        ]


def _mdns_key(row: dict) -> str:
    return str(
        row.get("worker_id")
        or row.get("service_name")
        or row.get("ip")
        or row.get("name")
        or ""
    )


def _mdns_rows_from_state(
    services: list[dict],
    last_seen: dict,
    fallback_at: float,
    current: float,
) -> list[dict]:
    rows: list[dict] = []
    for raw in services:
        row = dict(raw)
        key = _mdns_key(row)
        seen = float(last_seen.get(key) or row.get("last_seen") or fallback_at or current)
        age = max(0.0, current - seen)
        row["last_seen"] = seen
        row["age_s"] = round(age, 1)
        row["stale"] = age > MDNS_STALE_AFTER
        rows.append(row)
    return rows


def _mdns_rows_snapshot(now: float | None = None) -> list[dict]:
    current = time.time() if now is None else now
    with _mdns_lock:
        return _mdns_rows_from_state(
            [dict(row) for row in (_mdns_cache.get("services") or [])],
            dict(_mdns_cache.get("last_seen") or {}),
            float(_mdns_cache.get("at") or 0.0),
            current,
        )


def mdns_services(force: bool = False) -> list[dict]:
    """Cached mDNS discovery of PrivateLM worker advertisements.

    A single missed multicast round must not erase a phone's last measured
    RAM. Entries are merged by stable worker id/service name and retained with
    an explicit stale flag until ``MDNS_STALE_TTL``.
    """
    if env("COMPUTE_KOMBINAT_MDNS_DISCOVERY", "1").strip().lower() in {"0", "false", "off", "no"}:
        return []
    now = time.time()
    with _mdns_lock:
        age = now - float(_mdns_cache.get("at") or 0.0)
        if not force and age < MDNS_CACHE_TTL and _mdns_cache.get("at"):
            return _mdns_rows_from_state(
                [dict(row) for row in (_mdns_cache.get("services") or [])],
                dict(_mdns_cache.get("last_seen") or {}),
                float(_mdns_cache.get("at") or 0.0),
                now,
            )
    try:
        discovered = discover_privatelm_services(timeout=1.2)
    except Exception:  # noqa: BLE001 - discovery must never break state
        discovered = None
    with _mdns_lock:
        now = time.time()
        existing = {
            _mdns_key(row): dict(row)
            for row in (_mdns_cache.get("services") or [])
            if isinstance(row, dict) and _mdns_key(row)
        }
        last_seen = dict(_mdns_cache.get("last_seen") or {})
        if discovered is not None:
            for row in discovered:
                if not isinstance(row, dict):
                    continue
                key = _mdns_key(row)
                if not key:
                    continue
                # Deduplicate repeated discovery advertisements for the same
                # worker identity or same ip:port, preserving freshest fields.
                endpoint_key = ""
                if row.get("ip"):
                    endpoint_key = f"{row.get('ip')}:{row.get('port') or ''}"
                duplicate_key = None
                for existing_key, existing_row in existing.items():
                    if existing_key == key:
                        duplicate_key = existing_key
                        break
                    if endpoint_key and existing_row.get("ip") and (
                        f"{existing_row.get('ip')}:{existing_row.get('port') or ''}"
                        == endpoint_key
                    ):
                        duplicate_key = existing_key
                        break
                if duplicate_key is not None and duplicate_key != key:
                    base = existing.pop(duplicate_key)
                    if duplicate_key in last_seen:
                        last_seen[key] = max(
                            float(last_seen.get(key) or 0.0),
                            float(last_seen.pop(duplicate_key) or 0.0),
                        )
                    existing[key] = {**dict(base), **dict(row)}
                last_seen[key] = now
                merged = dict(existing.get(key) or {})
                merged.update(row)
                merged["last_seen"] = now
                existing[key] = merged
        # Prune expired entries both after normal scans and after discovery
        # errors so stale cache entries cannot live forever.
        _mdns_cache["services"] = [
            row
            for key, row in existing.items()
            if now - float(last_seen.get(key, row.get("last_seen") or now)) <= MDNS_STALE_TTL
        ]
        _mdns_cache["last_seen"] = last_seen
        _mdns_cache["at"] = now
        return _mdns_rows_from_state(
            [dict(row) for row in (_mdns_cache.get("services") or [])],
            dict(_mdns_cache.get("last_seen") or {}),
            float(_mdns_cache.get("at") or 0.0),
            now,
        )


def _positive_metric(metrics: dict, keys: tuple[str, ...]) -> float | None:
    for key in keys:
        raw = metrics.get(key)
        if raw is None or isinstance(raw, bool):
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if value > 0 and value == value and value not in (float("inf"), float("-inf")):
            return value
    return None


def _registry_rows() -> list[dict]:
    try:
        expired = WORKER_REGISTRY.expire_stale()
        if expired:
            endpoints: list[str] = []
            for row in expired:
                endpoints.extend(_registry_row_endpoints(row))
            if endpoints:
                _clear_rpc_probe_failures(endpoints)
            _invalidate_state_cache()
        return WORKER_REGISTRY.snapshot()
    except Exception:  # noqa: BLE001
        return []


def _registry_row_endpoints(row: Mapping | None) -> list[str]:
    if not isinstance(row, Mapping):
        return []
    endpoints: list[str] = []
    box = row.get("endpoints") if isinstance(row.get("endpoints"), Mapping) else {}
    for value in (
        box.get("rpc"),
        box.get("lan"),
        box.get("tailscale"),
        row.get("endpoint"),
    ):
        text = str(value or "").strip()
        if text and _endpoint_valid(text):
            endpoints.append(text)
    return endpoints


def _endpoint_valid(text: str) -> bool:
    return endpoint_host_port(text) is not None


def _platform_from_mdns(row: Mapping) -> str | None:
    text = " ".join(
        str(row.get(key) or "")
        for key in ("name", "model", "host", "service_name")
    ).lower()
    if "ipad" in text or "iphone" in text or "ios" in text:
        return "ios"
    if any(token in text for token in ("galaxy", "sm-", "pixel", "android", "s23", "s10")):
        return "android"
    return None


def _hydrated_mdns_worker_rows(registered_rows: list[dict], *, now: float | None = None) -> list[dict]:
    """Expose fresh mDNS-advertised phones in the registry view without inventing tokens."""
    current = time.time() if now is None else float(now)
    try:
        mdns_rows = mdns_services()
    except Exception:  # noqa: BLE001
        mdns_rows = []
    registered_identifiers: set[str] = set()
    registered_endpoints: set[str] = set()
    registered_hosts: set[str] = set()
    for row in registered_rows:
        if not isinstance(row, Mapping):
            continue
        for key in ("device_id", "name"):
            value = str(row.get(key) or "").strip().lower()
            if value:
                registered_identifiers.add(value)
        for endpoint in _registry_row_endpoints(row):
            registered_endpoints.add(_normalized_endpoint(endpoint))
            parsed = endpoint_host_port(endpoint)
            if parsed:
                registered_hosts.add(parsed[0].strip("[]").lower())
    hydrated: list[dict] = []
    seen_hydrated_ids: set[str] = set()
    seen_hydrated_endpoints: set[str] = set()
    for row in mdns_rows:
        if not isinstance(row, Mapping) or row.get("stale") is True:
            continue
        ip = str(row.get("ip") or "").strip().strip("[]")
        port = row.get("port")
        if not ip:
            continue
        endpoint = f"{ip}:{int(port)}" if isinstance(port, (int, float)) and int(port) > 0 else None
        worker_id = str(row.get("worker_id") or "").strip() or None
        name = str(row.get("model") or row.get("name") or worker_id or endpoint or ip).strip()
        identifiers = {
            str(value).strip().lower()
            for value in (worker_id, name, row.get("service_name"), endpoint)
            if str(value or "").strip()
        }
        if identifiers & registered_identifiers:
            continue
        if endpoint and _normalized_endpoint(endpoint) in registered_endpoints:
            continue
        if ip.lower() in registered_hosts:
            continue
        txt = dict(row.get("txt") or {}) if isinstance(row.get("txt"), Mapping) else {}
        last_seen = row.get("last_seen") if isinstance(row.get("last_seen"), (int, float)) else None
        observed_iso = _iso_timestamp(last_seen) if last_seen is not None else None
        age_s = row.get("age_s")
        if isinstance(age_s, (int, float)) and not isinstance(age_s, bool):
            age_s = round(float(age_s), 1)
        elif last_seen is not None:
            age_s = round(max(0.0, current - float(last_seen)), 1)
        else:
            age_s = None
        rpc_protocol = _device_policy.extract_worker_rpc_protocol(row)
        allocatable = mobile_rpc_policy.explicit_allocatable_mib(row)
        memory_total = row.get("total_ram_mb")
        memory_available = row.get("ram_mb")
        public = {
            "device_id": worker_id or endpoint or name,
            "name": name,
            "platform": _platform_from_mdns(row),
            "kind": "phone" if _platform_from_mdns(row) in {"android", "ios"} else None,
            "mobile": _platform_from_mdns(row) in {"android", "ios"},
            "endpoints": {
                "lan": endpoint,
                "rpc": endpoint,
                "tailscale": None,
            },
            "endpoint_transports": {
                "lan": "lan" if endpoint else None,
                "rpc": "lan" if endpoint else None,
                "tailscale": None,
            },
            "transport": "lan" if endpoint else None,
            "transport_mode": "lan" if endpoint else None,
            "capabilities": {
                "mdns": True,
                "rpc": rpc_protocol is not None,
                "txt": txt,
            },
            "rpc_protocol": rpc_protocol,
            "reported_rpc_protocol": row.get("proto") or row.get("version"),
            "runtime_version": row.get("runtime_version") or row.get("engine"),
            "allocatable_mib": allocatable,
            "memory_total_mib": memory_total if isinstance(memory_total, (int, float)) and not isinstance(memory_total, bool) else None,
            "memory_available_mib": memory_available if isinstance(memory_available, (int, float)) and not isinstance(memory_available, bool) else None,
            "metrics": {
                key: value
                for key, value in (
                    ("memory_total_mib", memory_total),
                    ("memory_available_mib", memory_available),
                    ("allocatable_mib", allocatable),
                )
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            },
            "metrics_observed_at": last_seen,
            "metrics_received_at": last_seen,
            "metrics_stale": False,
            "bandwidth_gbps": row.get("bandwidth_gbps"),
            "port": int(port) if isinstance(port, (int, float)) and int(port) > 0 else None,
            "worker_id": worker_id,
            "registered_at": None,
            "last_heartbeat_at": None,
            "observed_at": observed_iso,
            "last_seen": last_seen,
            "age_s": age_s,
            "agent_state": "mdns_advertised",
            "stale": False,
            "fresh": True,
            "authenticated": False,
            "binding": None,
            "token_expired": None,
            "token_expires_at": None,
            "registration_source": "mdns",
            "source": "mdns",
            "hydrated": True,
            "mdns": {
                "service_name": row.get("service_name"),
                "worker_id": worker_id,
                "model": row.get("model"),
                "version": row.get("version"),
                "proto": row.get("proto"),
                "engine": row.get("engine"),
                "txt": txt,
                "age_s": age_s,
                "stale": False,
            },
        }
        contract, contract_source = _select_mobile_contract(row, None, now=current)
        _apply_contract_to_row(public, contract, allocatable_source_label="mdns")
        public["mobile_telemetry_source"] = contract_source
        public["observed_at"] = public.get("observed_at") or contract.get("observed_at")
        public["telemetry_quality"] = contract.get("telemetry_quality")
        public["memory_contract"] = dict(contract)
        # Never emit duplicate hydrated rows for the same identity or endpoint.
        identity = str(public.get("device_id") or "").strip().lower()
        endpoint_key = _normalized_endpoint(endpoint or "")
        if (identity and identity in seen_hydrated_ids) or (
            endpoint_key and endpoint_key in seen_hydrated_endpoints
        ):
            continue
        if identity:
            seen_hydrated_ids.add(identity)
        if endpoint_key:
            seen_hydrated_endpoints.add(endpoint_key)
        hydrated.append(public)
    return hydrated


def _worker_registry_view(*, now: float | None = None) -> list[dict]:
    current = time.time() if now is None else float(now)
    rows = _registry_rows()
    for row in rows:
        if isinstance(row, dict):
            row.pop("registration_token", None)
            row.pop("token_hash", None)
            if mobile_rpc_policy.is_mobile_row(row) and not isinstance(row.get("memory_contract"), Mapping):
                contract, contract_source = _select_mobile_contract(None, row, now=current)
                _apply_contract_to_row(
                    row, contract, allocatable_source_label="worker_registry"
                )
                row["mobile_telemetry_source"] = contract_source
                row["telemetry_quality"] = contract.get("telemetry_quality")
                row["memory_contract"] = dict(contract)
    hydrated = _hydrated_mdns_worker_rows(rows, now=current)
    combined = rows + hydrated
    try:
        monitor_snapshot = mobile_runtime.runtime_snapshot(now=current)
    except Exception:  # noqa: BLE001
        monitor_snapshot = {}
    monitor_endpoints = (
        monitor_snapshot.get("endpoints")
        if isinstance(monitor_snapshot, Mapping)
        else {}
    ) or {}
    for row in combined:
        if not isinstance(row, dict):
            continue
        if not (
            mobile_rpc_policy.is_mobile_row(row)
            or str(row.get("kind") or "").strip().lower() in {"phone", "unified"}
        ):
            continue
        endpoints = _registry_row_endpoints(row)
        endpoint_key = _normalized_endpoint(endpoints[0]) if endpoints else ""
        entry = monitor_endpoints.get(endpoint_key) if endpoint_key else None
        stage = ""
        if isinstance(entry, Mapping):
            entry_state = str(entry.get("state") or entry.get("stage") or "")
            if entry_state in {
                mobile_runtime.STAGE_PLANNED,
                mobile_runtime.STAGE_SERVING,
                mobile_runtime.STAGE_FAILED,
                mobile_runtime.STAGE_DRAINED,
                mobile_runtime.STAGE_QUARANTINED,
            }:
                stage = entry_state
        if not stage:
            quality = str(row.get("telemetry_quality") or "").strip().lower()
            fresh_telemetry = quality in {"measured", "estimated"} and row.get("allocatable_memory") is not None
            qualified = bool(row.get("qualified")) or bool(
                row.get("inference_member")
            ) or str(row.get("qualification_state") or "").strip().lower() in {
                "inferencequalified",
                "activeworker",
            }
            if qualified:
                stage = mobile_runtime.STAGE_RPC_QUALIFIED
            elif fresh_telemetry:
                stage = mobile_runtime.STAGE_TELEMETRY_READY
            else:
                stage = mobile_runtime.STAGE_DISCOVERED
        row["placement_stage"] = stage
        row["mobile_placement_stage"] = stage
        if isinstance(entry, Mapping):
            row["runtime_monitor"] = dict(entry)
            row["excluded_reason"] = entry.get("reason") if entry.get("unavailable") else row.get("excluded_reason")
            row["exclusion_code"] = entry.get("code") if entry.get("unavailable") else row.get("exclusion_code")
            row["drained"] = bool(entry.get("drained"))
            row["quarantined"] = bool(entry.get("quarantined"))
    return combined


def _fresh_registry_row_for_peer(peer: dict, rows: list[dict], mdns: dict | None = None) -> dict | None:
    ip = str(peer.get("ip") or "").strip()
    lan_ip = str(peer.get("lan_ip") or "").strip()
    names = {str(peer.get("name") or "").strip().lower(), ip, lan_ip}
    address_set = {value for value in (ip, lan_ip) if value}
    mdns_id = str((mdns or {}).get("worker_id") or "").strip().lower()
    if mdns_id:
        names.add(mdns_id)
    for row in rows:
        if not isinstance(row, dict):
            continue
        if (
            row.get("stale") is True
            or row.get("metrics_stale") is True
            or str(row.get("agent_state") or "").lower() in {"offline", "stale"}
        ):
            continue
        identifiers = {
            str(row.get("device_id") or "").strip().lower(),
            str(row.get("name") or "").strip().lower(),
        }
        if mdns_id:
            identifiers.add(mdns_id)
        if identifiers & {name for name in names if name}:
            return row
        endpoints = row.get("endpoints") if isinstance(row.get("endpoints"), Mapping) else {}
        endpoint_values = [endpoints.get("lan"), endpoints.get("tailscale"), endpoints.get("rpc")]
        for endpoint in endpoint_values:
            parsed = endpoint_host_port(str(endpoint or ""))
            host = (parsed[0] if parsed else str(endpoint or "")).strip().lower()
            if host and host in address_set | {name for name in names if name}:
                return row
    return None


def _auto_recover_quarantined_mobile_workers(rows: list[dict]) -> None:
    """Re-qualify quarantined phones only after fresh telemetry + fresh gates.

    Runtime monitor recovery already requires a fresh observation after the
    failure.  Persisted qualification gates (canary + latency) must still be
    valid and fresh; otherwise the worker remains quarantined for operator
    requalification.
    """
    try:
        snapshot = mobile_runtime.runtime_snapshot()
    except Exception:  # noqa: BLE001
        return
    recovered: set[str] = set()
    for entry in snapshot.get("devices") or []:
        if not isinstance(entry, Mapping):
            continue
        endpoint = str(entry.get("endpoint") or "")
        if not endpoint or not entry.get("recovered_at"):
            continue
        if str(entry.get("state") or "") != mobile_runtime.STAGE_TELEMETRY_READY:
            continue
        if not worker_states.is_quarantined(endpoint):
            recovered.add(endpoint)
            continue
        record = mobile_qualification.get_qualification(endpoint)
        check = mobile_canary.qualification_gates_fresh(record)
        if not check.get("ok"):
            continue
        try:
            mobile_qualification.apply_record_to_worker_states(
                record or {},
                worker_states_module=worker_states,
                requalify=True,
            )
            recovered.add(endpoint)
        except (ValueError, RuntimeError):
            continue
    if recovered:
        try:
            _clear_rpc_probe_failures(sorted(recovered))
        except Exception:  # noqa: BLE001
            pass


def _apply_mobile_telemetry(
    item: dict,
    peer: dict,
    mdns: dict | None,
    registry_rows: list[dict],
) -> None:
    """Attach measured phone memory from mDNS or worker registration.

    Mobile RPC discovery is deliberately not used for phone memory; these
    values come from the worker's own OS-advertised telemetry. Missing values
    stay null rather than being estimated.  The normalized memory contract
    records explicit ``alloc`` measurements vs raw available RAM estimates,
    observation timestamp and ``telemetry_quality`` (measured/estimated/stale/
    unavailable).  Stale/unavailable telemetry has zero scheduling capacity in
    the planner and memory admission.
    """
    item_mdns: dict = {}
    mdns_row: dict | None = None
    mdns_stale = False
    if isinstance(mdns, dict):
        mdns_row = dict(mdns)
        ram_mb = mdns.get("ram_mb")
        total_mb = mdns.get("total_ram_mb")
        mdns_stale = bool(mdns.get("stale"))
        if isinstance(ram_mb, (int, float)) and ram_mb > 0:
            item["ram_free"] = int(ram_mb) * 1024 * 1024
            item["ram_free_source"] = "mdns_stale" if mdns_stale else "mdns_txt"
            item["memory_source"] = "mdns_stale" if mdns_stale else "mdns_available"
        if isinstance(total_mb, (int, float)) and total_mb > 0:
            item["ram_total"] = int(total_mb) * 1024 * 1024
            item["ram_total_source"] = "mdns_stale" if mdns_stale else "mdns_txt"
        mdns_allocatable = mobile_rpc_policy.explicit_allocatable_mib(mdns)
        if mdns_allocatable is not None:
            item["allocatable_mib"] = mdns_allocatable
            item["allocatable_mib_source"] = "mdns"
        item_mdns = {
            "service_name": mdns.get("service_name"),
            "worker_id": mdns.get("worker_id"),
            "model": mdns.get("model"),
            "version": mdns.get("version"),
            "proto": mdns.get("proto"),
            "rpc_protocol": mdns.get("rpc_protocol"),
            "engine": mdns.get("engine"),
            "runtime_version": mdns.get("runtime_version"),
            "txt": dict(mdns.get("txt") or {}),
            "bandwidth_gbps": mdns.get("bandwidth_gbps"),
            "ram_available_mib": ram_mb,
            "ram_total_mib": total_mb,
            "reserve_mib": mdns.get("reserve_mib"),
            "rss_mib": mdns.get("rss_mib"),
            "native_allocations_mib": mdns.get("native_allocations_mib"),
            "backend_cache_mib": mdns.get("backend_cache_mib"),
            "stale": mdns_stale,
            "age_s": mdns.get("age_s"),
            "observed_at": _iso_timestamp(mdns.get("last_seen") or mdns.get("observed_at")),
            "source": "mdns",
        }
        if mdns_allocatable is not None:
            item_mdns["allocatable_mib"] = mdns_allocatable
        if mdns.get("worker_id"):
            item["worker_id"] = mdns.get("worker_id")
        if mdns.get("bandwidth_gbps") is not None:
            item["bandwidth_gbps"] = mdns.get("bandwidth_gbps")
    row = _fresh_registry_row_for_peer(peer, registry_rows, mdns)
    if row is not None:
        metrics = row.get("metrics") if isinstance(row.get("metrics"), Mapping) else {}
        total_mib = _positive_metric(
            metrics,
            ("memory_total_mib", "memory_total_mb", "ram_total_mib", "ram_total_mb", "total_memory_mib"),
        )
        available_mib = _positive_metric(
            metrics,
            ("memory_available_mib", "memory_available_mb", "ram_free_mib", "ram_free_mb", "available_ram_mb", "available_memory_mib"),
        )
        if total_mib is not None:
            item["ram_total"] = int(total_mib) * 1024 * 1024
        if available_mib is not None:
            item["ram_free"] = int(available_mib) * 1024 * 1024
            item["ram_free_source"] = "worker_registry"
            item["memory_source"] = "worker_registry"
        registry_allocatable = mobile_rpc_policy.explicit_allocatable_mib(row)
        if registry_allocatable is not None:
            item["allocatable_mib"] = registry_allocatable
            item["allocatable_mib_source"] = "worker_registry"
        item["worker_id"] = row.get("device_id") or item.get("worker_id")
        item_mdns["registry"] = {
            "device_id": row.get("device_id"),
            "name": row.get("name"),
            "platform": row.get("platform"),
            "agent_state": row.get("agent_state"),
            "stale": bool(row.get("stale")),
            "metrics_stale": bool(row.get("metrics_stale")),
            "metrics": dict(metrics),
            "capabilities": dict(row.get("capabilities") or {}),
            "rpc_protocol": row.get("rpc_protocol"),
            "expected_rpc_protocol": row.get("expected_rpc_protocol"),
            "runtime_version": row.get("runtime_version"),
            "endpoints": dict(row.get("endpoints") or {}) if isinstance(row.get("endpoints"), Mapping) else {},
            "transport": row.get("transport"),
            "endpoint_transports": dict(row.get("endpoint_transports") or {}) if isinstance(row.get("endpoint_transports"), Mapping) else {},
            "observed_at": _iso_timestamp(row.get("observed_at") or row.get("last_heartbeat_at") or row.get("metrics_observed_at")),
            "metrics_observed_at": row.get("metrics_observed_at"),
            "last_heartbeat_at": row.get("last_heartbeat_at"),
            "source": "worker_registry",
        }
        if registry_allocatable is not None:
            item_mdns["registry"]["allocatable_mib"] = registry_allocatable
        for key in (
            "reserve_mib",
            "rss_mib",
            "native_allocations_mib",
            "backend_cache_mib",
            "allocatable_mib",
            "memory_total_mib",
            "memory_available_mib",
        ):
            if row.get(key) is not None:
                item_mdns["registry"][key] = row.get(key)
    # Normalize the memory contract from the freshest live source (fresh
    # worker registry > fresh mDNS; stale sources are reported as stale with
    # zero scheduling capacity).
    contract, contract_source = _select_mobile_contract(
        mdns_row,
        row,
    )
    _apply_contract_to_row(item, contract, allocatable_source_label=contract_source)
    item["mobile_telemetry_source"] = contract_source
    if item_mdns:
        item_mdns["telemetry_quality"] = contract.get("telemetry_quality")
        item_mdns["observed_at"] = contract.get("observed_at") or item_mdns.get("observed_at")
        if contract.get("allocatable_memory") is not None:
            item_mdns["allocatable_mib"] = contract.get("allocatable_memory")
        item_mdns["memory_contract"] = {
            key: contract.get(key)
            for key in _MOBILE_CONTRACT_ROW_KEYS
        }
        item["mdns"] = item_mdns

def _devices_for_ip(by_endpoint: dict[str, list[dict]], ip: str) -> list[dict]:
    return [
        dev
        for endpoint, group in by_endpoint.items()
        if endpoint.rsplit(":", 1)[0] == ip
        for dev in group
    ]


def _server_owned_endpoint(endpoint: object) -> bool:
    parsed = endpoint_host_port(str(endpoint or ""))
    if parsed is None:
        return False
    host, port = parsed
    host_norm = host.strip("[]").lower()
    if SERVER_ENDPOINT and _normalized_endpoint(str(endpoint)) == _normalized_endpoint(SERVER_ENDPOINT):
        return True
    if (
        SERVER_PROBE_HOST
        and host_norm == SERVER_PROBE_HOST.strip("[]").lower()
        and port == SERVER_PROBE_PORT
    ):
        return True
    # On the Linux dashboard the loopback worker on SERVER_PROBE_PORT is the
    # server CPU/GPU pool, not the Windows PC pool. layer_split.classify only
    # knows PC_HOST here, so correct the exposed label in server state.
    if (
        os.name != "nt"
        and host_norm in _LOOPBACK_HOSTS
        and port == SERVER_PROBE_PORT
    ):
        return True
    return False


def _pc_owned_endpoint(endpoint: object) -> bool:
    if not PC_ENDPOINT:
        return False
    return _normalized_endpoint(str(endpoint)) == _normalized_endpoint(PC_ENDPOINT)


def _correct_pool_kind(endpoint: object, kind: str | None) -> str | None:
    if not kind:
        return kind
    if _server_owned_endpoint(endpoint):
        if kind in {"pc-cpu", "cpu"}:
            return "server-cpu"
        if kind == "gpu":
            return "server-gpu"
    elif _pc_owned_endpoint(endpoint):
        if kind in {"extra-cpu", "cpu"}:
            return "pc-cpu"
        if kind == "extra-gpu":
            return "gpu"
    return kind


def _infer_pool_kind(endpoint: object, total_mib: object) -> str:
    try:
        total = int(total_mib or 0)
    except (TypeError, ValueError):
        total = 0
    is_gpu = 0 < total < 8000
    if _server_owned_endpoint(endpoint):
        return "server-gpu" if is_gpu else "server-cpu"
    if _pc_owned_endpoint(endpoint):
        return "gpu" if is_gpu else "pc-cpu"
    return "extra-gpu" if is_gpu else "extra-cpu"


def _correct_pool_kinds_in_rows(rows: object) -> None:
    if not isinstance(rows, list):
        return
    for row in rows:
        if not isinstance(row, dict):
            continue
        endpoint = row.get("endpoint")
        if row.get("kind"):
            row["kind"] = _correct_pool_kind(endpoint, str(row["kind"]))
        elif endpoint:
            # Always provide a fallback kind. Unconfigured endpoints honestly
            # become extra-* pools instead of leaking a missing kind to the UI.
            row["kind"] = _infer_pool_kind(endpoint, row.get("total_mib"))


def _active_endpoints_for_peer(peer: dict, active_ctx: dict) -> list[str]:
    if not active_ctx.get("active"):
        return []
    active_list = list(active_ctx.get("endpoints") or [])
    if not active_list:
        return []
    candidates: set[str] = set()

    def add_endpoint(value: object) -> None:
        text = str(value or "").strip()
        if not text:
            return
        candidates.add(_normalized_endpoint(text))

    name = str(peer.get("name") or "")
    if name:
        add_endpoint(LAYER_ENDPOINTS.get(name))
    if PC_NAME and name == PC_NAME:
        add_endpoint(PC_ENDPOINT)
    if SERVER_NAME and name == SERVER_NAME:
        add_endpoint(SERVER_ENDPOINT)
        if SERVER_PROBE_HOST:
            add_endpoint(f"{SERVER_PROBE_HOST}:{SERVER_PROBE_PORT}")
    if PHONE_NAME and name == PHONE_NAME:
        add_endpoint(PHONE_ENDPOINT)
    peer_hosts = {
        str(value or "").strip().strip("[]").lower()
        for value in (peer.get("ip"), peer.get("lan_ip"), peer.get("tailscale_ip"))
        if str(value or "").strip()
    }
    for endpoint in configured_rpc_endpoints():
        parsed = endpoint_host_port(endpoint)
        if parsed and parsed[0].strip("[]").lower() in peer_hosts:
            add_endpoint(endpoint)
    os_name = str(peer.get("os") or "").strip().lower()
    for endpoint in active_list:
        parsed = endpoint_host_port(endpoint)
        if not parsed:
            continue
        host, port = parsed
        host_norm = host.strip("[]").lower()
        if host_norm in peer_hosts:
            add_endpoint(endpoint)
        elif host_norm in _LOOPBACK_HOSTS:
            if name == SERVER_NAME and os.name != "nt" and port == SERVER_PROBE_PORT:
                add_endpoint(endpoint)
            elif name == PC_NAME and os.name == "nt":
                add_endpoint(endpoint)
            elif os_name == "linux" and port == SERVER_PROBE_PORT:
                add_endpoint(endpoint)
    return [endpoint for endpoint in active_list if endpoint in candidates]


def _devices_for_normalized_endpoints(
    by_endpoint_norm: dict[str, list[dict]],
    endpoints: list[str] | set[str],
) -> list[dict]:
    out: list[dict] = []
    seen: set[tuple] = set()
    for endpoint in endpoints:
        key = _normalized_endpoint(str(endpoint or ""))
        if not key or key in seen:
            continue
        seen.add(key)
        out.extend(by_endpoint_norm.get(key, []))
    return out


def _peer_host_keys(peer: Mapping) -> set[str]:
    keys: set[str] = set()
    values: list[object] = [
        peer.get("ip"),
        peer.get("lan_ip"),
        peer.get("tailscale_ip"),
        peer.get("endpoint"),
        peer.get("rpc_endpoint"),
        peer.get("lan_endpoint"),
        peer.get("tailscale_endpoint"),
    ]
    endpoints = peer.get("endpoints")
    if isinstance(endpoints, Mapping):
        values.extend(endpoints.values())
    for value in values:
        text = str(value or "").strip()
        if not text:
            continue
        keys.add(text.lower())
        parsed = endpoint_host_port(text)
        host = parsed[0] if parsed else text.rsplit(":", 1)[0]
        if host:
            keys.add(host.strip("[]").lower())
    return {key for key in keys if key}


def _registry_row_memory(row: Mapping | None) -> dict | None:
    if not isinstance(row, Mapping):
        return None
    if (
        row.get("stale") is True
        or row.get("metrics_stale") is True
        or str(row.get("agent_state") or "").lower() in {"offline", "stale"}
    ):
        return None
    metrics = row.get("metrics")
    if not isinstance(metrics, Mapping):
        return None
    available = _positive_metric(
        metrics,
        ("memory_available_mib", "memory_available_mb", "available_ram_mib", "ram_available_mib"),
    )
    total = _positive_metric(
        metrics,
        ("memory_total_mib", "memory_total_mb", "total_ram_mib", "ram_total_mib"),
    )
    if available is None:
        return None
    raw_reserve = metrics.get("memory_reserve_mib", metrics.get("reserve_ram_mib"))
    reserve: float | None = None
    if not isinstance(raw_reserve, bool) and isinstance(raw_reserve, (int, float)):
        candidate = float(raw_reserve)
        if candidate == candidate and candidate >= 0:
            reserve = candidate
    observed = (
        row.get("metrics_observed_at")
        or row.get("last_heartbeat_at")
        or row.get("updated_at")
    )
    return {
        "available_mib": float(available),
        "total_mib": float(total) if total is not None else None,
        "reserve_mib": reserve,
        "source": "worker_registry",
        "observed_at": _iso_timestamp(observed),
        "stale": False,
    }


def _host_memory_samples(
    peers: list[dict],
    registry_rows: list[dict],
    *,
    local_total: int,
    local_free: int,
    local_observed_at: str | None,
    srv: Mapping,
) -> dict[str, dict]:
    """Build pure OS/worker memory samples for host-RAM pool caps."""
    samples: dict[str, dict] = {}
    server_keys = {"127.0.0.1", "localhost", "::1"}
    for raw in (SERVER_ENDPOINT, SERVER_PROBE_HOST):
        parsed = endpoint_host_port(str(raw or ""))
        host = parsed[0] if parsed else str(raw or "").strip()
        if host:
            server_keys.add(host.strip("[]").lower())
    for peer in peers:
        if SERVER_NAME and str(peer.get("name") or "") == SERVER_NAME:
            server_keys.update(_peer_host_keys(peer))
    available_bytes = local_free
    if not available_bytes and isinstance(srv, Mapping) and srv.get("ok"):
        try:
            available_bytes = int(srv.get("free") or 0)
        except (TypeError, ValueError):
            available_bytes = 0
    if available_bytes > 0:
        try:
            reserve_mib = max(
                0.0,
                float(env("COMPUTE_KOMBINAT_LINUX_MEMORY_RESERVE_MIB", "0") or "0"),
            )
        except (TypeError, ValueError):
            reserve_mib = 0.0
        sample = {
            "available_mib": available_bytes / (1024 * 1024),
            "total_mib": (
                local_total / (1024 * 1024)
                if local_total > 0
                else None
            ),
            "reserve_mib": reserve_mib,
            "source": "os_memory_status",
            "observed_at": local_observed_at,
            "stale": False,
        }
        for key in server_keys:
            samples[key] = dict(sample)
    try:
        default_reserve = max(
            0.0,
            float(env("COMPUTE_KOMBINAT_WINDOWS_MEMORY_RESERVE_MIB", "0") or "0"),
        )
    except (TypeError, ValueError):
        default_reserve = 0.0
    seen_peer_names: set[str] = set()
    for peer in peers:
        name = str(peer.get("name") or "")
        if name in seen_peer_names:
            continue
        if is_mobile_os(peer.get("os")) or (PHONE_NAME and name == PHONE_NAME):
            continue
        if SERVER_NAME and name == SERVER_NAME:
            continue
        row = _fresh_registry_row_for_peer(peer, registry_rows)
        memory = _registry_row_memory(row)
        if memory is None:
            continue
        if memory.get("reserve_mib") is None:
            memory["reserve_mib"] = default_reserve
        keys = _peer_host_keys(peer)
        if isinstance(row, Mapping):
            keys.update(_peer_host_keys(row))
        for key in keys:
            samples[key] = dict(memory)
        seen_peer_names.add(name)
    return samples


_DEVICE_ROW_STATUS_FIELDS = (
    "id",
    "probe_id",
    "device_key",
    "backend_id",
    "persistent_device_key",
    "runtime_device_id",
    "placement_index",
    "active_placement",
    "selected",
    "serving",
    "standby",
    "not_selected",
    "selection_state",
    "planned_layers",
    "layers",
    "actual_layers",
    "layer_range",
    "exclusion_reason",
    "exclusion_code",
    "observation_source",
    "provenance",
    "observed_at",
    "memory_source",
    "allocatable_mib",
    "allocatable_mib_source",
    "qualified",
    "protocol_status",
)


def _device_public_row(row: Mapping) -> dict:
    """Coherent public device entry from one RPC/placement inventory row."""
    total_mib = row.get("total_mib")
    free_mib = row.get("free_mib")
    try:
        total = int(total_mib) * 1024 * 1024
    except (TypeError, ValueError):
        total = None
    try:
        free = int(free_mib) * 1024 * 1024
    except (TypeError, ValueError):
        free = None
    entry = {
        "endpoint": row.get("endpoint"),
        "total": total,
        "free": free,
        "kind": row.get("kind"),
    }
    if total_mib is not None:
        entry["total_mib"] = total_mib
    if free_mib is not None:
        entry["free_mib"] = free_mib
    for key in _DEVICE_ROW_STATUS_FIELDS:
        value = row.get(key)
        if value is not None:
            entry[key] = value
    return entry


def _gpu_descriptors_from_device_rows(rows: list[dict]) -> list[dict]:
    """Build GPU descriptors from measured device rows (no invented values)."""
    gpus: list[dict] = []
    for row in rows or []:
        if not isinstance(row, Mapping):
            continue
        kind = str(row.get("kind") or "").strip().lower()
        try:
            total = int(
                row.get("total")
                if row.get("total") is not None
                else int(row.get("total_mib") or 0) * 1024 * 1024
            )
        except (TypeError, ValueError):
            total = None
        try:
            free = int(
                row.get("free")
                if row.get("free") is not None
                else int(row.get("free_mib") or 0) * 1024 * 1024
            )
        except (TypeError, ValueError):
            free = None
        is_gpu = kind in {"gpu", "server-gpu", "extra-gpu"} or (
            total is not None and 0 < total < 8000 * 1024 * 1024
            and kind not in {"phone", "unified"}
        )
        if not is_gpu:
            continue
        gpus.append(
            {
                "name": row.get("name") or "GPU",
                "total": total,
                "free": free,
            }
        )
    return gpus


def _apply_resource_telemetry(
    item: dict,
    devs: list[dict],
    *,
    active_ctx: dict,
) -> None:
    """Populate RAM/VRAM from fresh RPC telemetry or verified placement rows."""
    usable: list[dict] = []
    for dev in devs:
        if not isinstance(dev, dict):
            continue
        try:
            total = int(dev.get("total_mib"))
            free = int(dev.get("free_mib"))
        except (TypeError, ValueError):
            continue
        if total < 0 or free < 0:
            continue
        row = dict(dev)
        row["total_mib"] = total
        row["free_mib"] = free
        row["kind"] = _correct_pool_kind(
            row.get("endpoint"),
            str(row.get("kind") or _infer_pool_kind(row.get("endpoint"), total)),
        )
        usable.append(row)
    if not usable:
        return
    apply_extra_memory(item, usable)
    sources = {
        str(row.get("observation_source") or row.get("provenance") or "").strip()
        for row in usable
        if row.get("observation_source") or row.get("provenance")
    }
    observed_values = [
        _iso_timestamp(row.get("observed_at"))
        for row in usable
        if _iso_timestamp(row.get("observed_at"))
    ]
    if "verified_placement" in sources:
        item["memory_source"] = "verified_placement"
        item["resource_provenance"] = "verified_placement"
        item["resource_observed_at"] = (
            max(observed_values) if observed_values else active_ctx.get("observed_at")
        )
    else:
        item.setdefault("memory_source", "rpc_probe")
        if sources:
            item["resource_provenance"] = ",".join(sorted(source for source in sources if source))
        if observed_values:
            item["resource_observed_at"] = max(observed_values)
    item["devices"] = [_device_public_row(row) for row in usable]


def _placement_worker_resources(active_ctx: dict, endpoint_norm: str) -> dict:
    rows = active_ctx.get("devices_by_endpoint", {}).get(endpoint_norm) or []
    big: list[dict] = []
    small: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            total = int(row.get("total_mib"))
            free = int(row.get("free_mib"))
        except (TypeError, ValueError):
            continue
        if total <= 0:
            continue
        entry = {"total": total, "free": max(0, free)}
        (big if total >= 8000 else small).append(entry)
    resources: dict = {}
    if big:
        resources["memory_total_mib"] = sum(item["total"] for item in big)
        resources["memory_available_mib"] = sum(item["free"] for item in big)
    if small:
        resources["vram_total_mib"] = sum(item["total"] for item in small)
        resources["vram_available_mib"] = sum(item["free"] for item in small)
    if resources:
        resources["sampled_at"] = active_ctx.get("observed_at")
    return resources


def _ensure_active_worker_membership(
    active_ctx: dict,
    names_by_endpoint: dict[str, str],
) -> None:
    """Keep the membership ladder aligned with verified placement evidence."""
    if not active_ctx.get("active"):
        return
    placed_norm = set(active_ctx.get("endpoints") or [])
    for raw_ep in active_ctx.get("raw_endpoints") or []:
        ep_norm = _normalized_endpoint(raw_ep)
        existing = None
        for row in worker_states.snapshot():
            if _normalized_endpoint(str(row.get("endpoint") or "")) == ep_norm:
                existing = row
                break
        endpoint = str((existing or {}).get("endpoint") or raw_ep)
        name = names_by_endpoint.get(ep_norm) or (existing or {}).get("name") or endpoint
        try:
            if (existing or {}).get("state") != worker_states.ACTIVE_WORKER:
                if worker_states.is_quarantined(endpoint):
                    worker_states.requalify(
                        endpoint,
                        name=name,
                        detail="verified placement requalification",
                    )
                worker_states.note_individually_verified(
                    endpoint,
                    name=name,
                    detail="active in verified coordinator placement",
                )
                worker_states.note_jointly_verified(endpoint, name=name, detail="verified placement")
                worker_states.mark_inference_qualified(
                    endpoint,
                    name=name,
                    detail="verified placement",
                )
                worker_states.mark_active_worker(
                    endpoint,
                    name=name,
                    detail="active in verified coordinator placement",
                )
            placement_resources = _placement_worker_resources(active_ctx, ep_norm)
            current = worker_states.get_worker(endpoint) or {}
            current_resources = (
                current.get("resources") if isinstance(current.get("resources"), dict) else {}
            )
            if placement_resources and any(
                value is not None and current_resources.get(key) != value
                for key, value in placement_resources.items()
            ):
                worker_states.update_device_metadata(
                    endpoint,
                    resources=placement_resources,
                )
        except (ValueError, RuntimeError):
            continue
    for existing in worker_states.snapshot():
        ep = str(existing.get("endpoint") or "")
        if not ep or _normalized_endpoint(ep) in placed_norm:
            continue
        if worker_states.is_explicitly_qualified(existing):
            continue
        if existing.get("inference_member") or existing.get("serving"):
            try:
                worker_states.standby(
                    ep,
                    name=existing.get("name"),
                    detail="standby: not in active verified placement",
                )
            except (ValueError, RuntimeError):
                continue


def _placement_excluded_rows(llama: Mapping | None, rpc_rows: list[dict]) -> list[dict]:
    """Normalize active placement excluded rows into API exclusion views."""
    if not isinstance(llama, Mapping):
        return []
    placement = llama.get("placement")
    if not isinstance(placement, Mapping):
        return []
    raw_rows = placement.get("excluded")
    if not isinstance(raw_rows, list):
        return []
    out: list[dict] = []
    for raw in raw_rows:
        if not isinstance(raw, Mapping):
            continue
        row = dict(raw)
        match = None
        for inventory in rpc_rows or []:
            if isinstance(inventory, Mapping) and _device_rows_match(row, inventory):
                match = inventory
                break
        if match is not None:
            for key in (
                "device_key",
                "backend_id",
                "persistent_device_key",
                "id",
                "probe_id",
                "endpoint",
                "kind",
                "total_mib",
                "free_mib",
                "mobile",
                "phone",
                "qualified",
                "protocol",
                "protocol_status",
                "rpc_protocol",
                "observation_source",
                "provenance",
                "observed_at",
                "memory_source",
            ):
                if row.get(key) is None and match.get(key) is not None:
                    row[key] = match.get(key)
        if row.get("total_mib") is not None and row.get("total") is None:
            try:
                row["total"] = int(float(row["total_mib"]) * 1024 * 1024)
            except (TypeError, ValueError):
                pass
        if row.get("free_mib") is not None and row.get("free") is None:
            try:
                row["free"] = int(float(row["free_mib"]) * 1024 * 1024)
            except (TypeError, ValueError):
                pass
        code = str(row.get("code") or "").strip().lower()
        reason = str(
            row.get("reason") or row.get("excluded_reason") or row.get("exclusion_reason") or ""
        )
        not_selected = code == "not_selected" or "not selected" in reason.lower()
        row.update(
            {
                "selected": False,
                "active_placement": False,
                "serving": False,
                "standby": not_selected,
                "not_selected": not_selected,
                "selection_state": "not_selected" if not_selected else "",
                "planned_layers": 0,
                "actual_layers": None,
                "layer_range": None,
            }
        )
        if not_selected:
            row.setdefault("excluded", True)
            row.setdefault("exclusion_code", "not_selected")
            row.setdefault("exclusion_reason", "Not selected in active placement")
        out.append(row)
    return out


def _merge_excluded_rows(base: list[dict], extra: list[dict]) -> list[dict]:
    """Merge exclusion rows by persistent device identity without duplicates."""
    merged = [dict(row) for row in (base or []) if isinstance(row, Mapping)]
    for row in extra or []:
        if not isinstance(row, Mapping):
            continue
        match_index = None
        for index, existing in enumerate(merged):
            if _device_rows_match(existing, row):
                match_index = index
                break
        if match_index is None:
            merged.append(dict(row))
            continue
        current = dict(merged[match_index])
        for key, value in row.items():
            if value is None:
                continue
            if key in {
                "selected",
                "active_placement",
                "serving",
                "standby",
                "not_selected",
                "selection_state",
                "planned_layers",
                "actual_layers",
                "layer_range",
                "total_mib",
                "free_mib",
                "total",
                "free",
                "device_key",
                "id",
                "probe_id",
                "code",
                "reason",
                "excluded_reason",
                "exclusion_code",
                "exclusion_reason",
                "excluded",
            } or current.get(key) is None:
                current[key] = value
        merged[match_index] = current
    return merged


def build_state(*, refresh_scope: str = "all") -> dict:
    telemetry_observed_epoch = time.time()
    peers = cluster_peers(probe_lan=refresh_scope != "core")
    live = discover_live_workers(scope=refresh_scope)
    mdns_rows = mdns_services()
    mdns_by_ip: dict[str, dict] = {
        str(row["ip"]): row
        for row in mdns_rows
        if isinstance(row, dict) and row.get("ip")
    }
    # Materialize phones that advertise PrivateLM over mDNS but are absent
    # from the static LAN/Tailscale inventory (for example after DHCP change
    # or when a new device is added without editing configuration). Stale
    # mDNS rows are never materialized as online workers.
    known_ips = {
        str(value)
        for peer in peers
        for value in (peer.get("ip"), peer.get("lan_ip"), peer.get("tailscale_ip"))
        if value
    }
    for row in mdns_rows:
        ip = str(row.get("ip") or "")
        if not ip or ip in known_ips or row.get("stale") is True:
            continue
        model = str(row.get("model") or row.get("name") or ip)
        lower = f"{model} {row.get('host') or ''} {row.get('service_name') or ''}".lower()
        os_name = "ios" if "iphone" in lower or "ipad" in lower or "ios" in lower else "android"
        peers.append(
            {
                "ip": ip,
                "name": model,
                "os": os_name,
                "status": "PrivateLM mDNS advertised",
                "online": True,
                "lan_online": True,
                "tailscale_online": False,
                "transport": "mdns",
                "worker_id": row.get("worker_id"),
                "role": peer_role(model, os_name),
                "unit_title": unit_title(model, os_name),
            }
        )
        known_ips.add(ip)
    registry_rows = _registry_rows()
    local_total, local_free = memory_status()
    local_memory_observed_at = _iso_timestamp(time.time())
    srv = server_stats()
    server_stats_observed_at = _iso_timestamp(time.time())
    if srv.get("ok"):
        _cache["server"] = srv
    elif _cache.get("server"):
        srv = dict(_cache["server"])
        srv["stale"] = True
        server_stats_observed_at = None
    if srv.get("stale") is True:
        server_stats_observed_at = None

    with _lock:
        phone_hosts = set(_cache.get("phone_hosts") or set())
        scan_message_text = _cache.get("scan_message") or ""
        schedule_mode = normalize_schedule_mode(_cache.get("schedule_mode"))
        schedule_model = str(_cache.get("schedule_model") or "")
        schedule_ctx = int(_cache.get("schedule_ctx") or 2048)
        auto_distribute = bool(_cache.get("auto_distribute", True))
        cached_plan = _cache.get("schedule_plan")
    if PHONE_HOST:
        phone_hosts.add(PHONE_HOST)
    if PHONE_PROBE_HOST:
        phone_hosts.add(PHONE_PROBE_HOST)
    for peer in peers:
        if is_mobile_os(peer.get("os")) or peer["name"] == PHONE_NAME:
            phone_hosts.add(peer["ip"])

    llama = llama_status()
    active_ctx = _verified_placement_context(llama)
    rpc = [
        dict(row)
        for row in (refresh_rpc(scope=refresh_scope, llama=llama) or [])
        if isinstance(row, dict)
    ]
    initial_probed_rpc_endpoints = {
        _normalized_endpoint(str(row.get("endpoint") or ""))
        for row in rpc
        if isinstance(row, dict) and row.get("endpoint")
    }
    active_selected_rows = _active_selected_device_rows(active_ctx)
    for row in rpc:
        endpoint = row.get("endpoint")
        parsed_endpoint = endpoint_host_port(str(endpoint or ""))
        endpoint_host = (parsed_endpoint[0] if parsed_endpoint else "").strip("[]").lower()
        raw_kind = str(row.get("kind") or "").strip().lower()
        if (
            row.get("mobile")
            or row.get("phone")
            or raw_kind in {"phone", "unified"}
            or (endpoint_host and endpoint_host in phone_hosts)
        ):
            if raw_kind not in {"phone", "unified"} and raw_kind:
                row.setdefault("original_kind", raw_kind)
            row["kind"] = raw_kind if raw_kind in {"phone", "unified"} else "phone"
            row["mobile"] = True
            row.setdefault("phone", True)
        elif raw_kind:
            row["kind"] = _correct_pool_kind(endpoint, raw_kind)
        else:
            row["kind"] = _infer_pool_kind(endpoint, row.get("total_mib"))
        row.setdefault("observation_source", "rpc_probe")
        row.setdefault("provenance", row["observation_source"])

    # Preserve complete known per-endpoint inventory while an active placement
    # covers only a subset of devices on an endpoint.
    if active_ctx.get("active"):
        with _lock:
            cached_inventory = [
                dict(row)
                for row in (_cache.get("rpc") or [])
                if isinstance(row, dict)
            ]
        if rpc:
            endpoint_order: list[str] = []
            grouped_rpc: dict[str, list[dict]] = {}
            for row in rpc:
                ep_key = _normalized_endpoint(str(row.get("endpoint") or ""))
                if not ep_key:
                    endpoint_order.append("")
                if ep_key not in grouped_rpc:
                    grouped_rpc[ep_key] = []
                    if ep_key not in endpoint_order:
                        endpoint_order.append(ep_key)
                grouped_rpc[ep_key].append(row)
            cached_by_ep: dict[str, list[dict]] = {}
            for row in cached_inventory:
                ep_key = _normalized_endpoint(str(row.get("endpoint") or ""))
                if ep_key:
                    cached_by_ep.setdefault(ep_key, []).append(row)
            merged_rpc: list[dict] = []
            for ep_key in endpoint_order:
                rows = grouped_rpc.get(ep_key, [])
                if ep_key and ep_key in cached_by_ep:
                    rows = _merge_endpoint_inventory_rows(
                        rows,
                        cached_by_ep.get(ep_key, []),
                        selected_rows=active_selected_rows,
                    )
                merged_rpc.extend(rows)
            rpc = merged_rpc

    # Verified active placement is authoritative: add any selected placement
    # observations (and complete enumeration hardware rows from the active
    # llama placement/membership) missing from secondary discovery.
    if active_ctx.get("active"):
        placement_inventory: list[dict] = []
        placement_inventory.extend(
            dict(row) for row in _placement_observation_rows(active_ctx)
        )
        try:
            active_map_rows = _active_coordinator_devices_by_endpoint(llama)
        except Exception:  # noqa: BLE001 - inventory fallback must not break state
            active_map_rows = {}
        for rows in (active_map_rows or {}).values():
            if isinstance(rows, list):
                placement_inventory.extend(
                    dict(row) for row in rows if isinstance(row, dict)
                )
        for row in placement_inventory:
            endpoint = str(row.get("endpoint") or "")
            key = _normalized_endpoint(endpoint)
            if not key:
                continue
            if any(_device_rows_match(row, existing) for existing in rpc):
                continue
            row["kind"] = _correct_pool_kind(
                endpoint,
                str(row.get("kind") or _infer_pool_kind(endpoint, row.get("total_mib"))),
            )
            if not row.get("observation_source"):
                row["observation_source"] = "placement_enumeration"
                row.setdefault("provenance", "placement_enumeration")
            rpc.append(row)

    host_memory_samples = _host_memory_samples(
        peers,
        registry_rows,
        local_total=local_total,
        local_free=local_free,
        local_observed_at=local_memory_observed_at,
        srv=srv,
    )
    rpc, host_memory_caps = apply_host_memory_caps(
        rpc,
        host_memory_samples,
        phone_hosts=phone_hosts,
    )
    if active_ctx.get("active"):
        active_failure_endpoints = [
            str(endpoint)
            for endpoint in (
                list(active_ctx.get("raw_endpoints") or [])
                + list(active_ctx.get("endpoints") or [])
            )
            if str(endpoint or "").strip()
        ]
        if active_failure_endpoints:
            _clear_rpc_probe_failures(active_failure_endpoints)
    rpc_probe_failures = _rpc_probe_failures_snapshot()
    rpc = _annotate_rpc_device_qualification(
        rpc,
        phone_hosts=phone_hosts,
        mdns_by_ip=mdns_by_ip,
        registry_rows=registry_rows,
        failures=rpc_probe_failures,
    )
    rpc = _annotate_device_selection_flags(
        rpc,
        selected_rows=active_selected_rows,
        active=bool(active_ctx.get("active")),
    )
    placement_excluded_devices = _placement_excluded_rows(llama, rpc)
    try:
        mobile_runtime.evaluate_rows(
            rpc,
            active_endpoints=set(active_ctx.get("endpoints") or []),
            active_placement=bool(active_ctx.get("active")),
            phase="serving" if active_ctx.get("active") else "monitoring",
        )
        _auto_recover_quarantined_mobile_workers(rpc)
        if active_ctx.get("active"):
            monitor_now = mobile_runtime.runtime_snapshot()
            for entry in monitor_now.get("devices") or []:
                if not isinstance(entry, Mapping):
                    continue
                ep_norm = _normalized_endpoint(str(entry.get("endpoint") or ""))
                if not ep_norm:
                    continue
                if str(entry.get("state") or "") not in {
                    mobile_runtime.STAGE_PLANNED,
                    mobile_runtime.STAGE_SERVING,
                }:
                    continue
                if ep_norm in {_normalized_endpoint(str(e)) for e in active_ctx.get("endpoints") or []} and ep_norm not in initial_probed_rpc_endpoints:
                    mobile_runtime.mark_drained(
                        ep_norm,
                        reason=(
                            "mobile worker disconnected from active placement "
                            "(missing from fresh RPC probe); fresh evidence required"
                        ),
                        code="worker_disconnected",
                        phase="serving",
                    )
        if active_ctx.get("active") and rpc_probe_failures:
            failure_keys = {
                _normalized_endpoint(str(key))
                for key in (rpc_probe_failures or {})
                if str(key or "").strip()
            }
            for active_ep in active_ctx.get("endpoints") or []:
                norm = _normalized_endpoint(str(active_ep))
                if not norm or norm not in failure_keys:
                    continue
                source_row = next(
                    (
                        row
                        for row in rpc
                        if _normalized_endpoint(str(row.get("endpoint") or "")) == norm
                        and mobile_rpc_policy.is_mobile_row(row)
                    ),
                    None,
                )
                if source_row is not None:
                    mobile_runtime.mark_drained(
                        norm,
                        reason="worker handshake/TCP probe failed during active placement",
                        code="worker_handshake_failed",
                        phase="serving",
                    )
    except Exception:  # noqa: BLE001 - monitor must never break state
        pass

    fresh_probe_rows = [
        row for row in rpc if row.get("observation_source") == "rpc_probe"
    ]
    with _lock:
        rpc_cache_at = _cache.get("rpc_at") or 0.0
        rpc_probe_observed_at = (
            (_cache.get("rpc_observed_at") or 0.0) if fresh_probe_rows else 0.0
        )
    if rpc_probe_observed_at:
        rpc_observed_iso = _iso_timestamp(rpc_probe_observed_at)
    else:
        observed_candidates = [
            _iso_timestamp(row.get("observed_at"))
            for row in fresh_probe_rows
            if _iso_timestamp(row.get("observed_at"))
        ]
        rpc_observed_iso = max(observed_candidates) if observed_candidates else None
    placement_observed_iso = active_ctx.get("observed_at")
    telemetry_observed_iso = _iso_timestamp(telemetry_observed_epoch)

    pc_probe = endpoint_host_port(PC_ENDPOINT)
    pc_rpc = (
        port_open(*pc_probe) if pc_probe is not None else port_open("127.0.0.1", PC_PROBE_PORT)
    )
    server_rpc = port_open(SERVER_PROBE_HOST, SERVER_PROBE_PORT) if SERVER_PROBE_HOST else False
    ollama = ollama_state()
    gpus = nvidia_gpus()
    by_endpoint: dict[str, list[dict]] = {}
    by_endpoint_norm: dict[str, list[dict]] = {}
    for dev in rpc:
        endpoint = str(dev.get("endpoint") or "")
        if not endpoint:
            continue
        by_endpoint.setdefault(endpoint, []).append(dev)
        by_endpoint_norm.setdefault(_normalized_endpoint(endpoint), []).append(dev)

    live_by_ip: dict[str, list[dict]] = {}
    live_by_name: dict[str, list[dict]] = {}
    for row in live:
        live_by_ip.setdefault(row["ip"], []).append(row)
        live_by_name.setdefault(row["name"], []).append(row)

    def normalized_devices_for(endpoint_values: list[str] | set[str]) -> list[dict]:
        return _devices_for_normalized_endpoints(by_endpoint_norm, endpoint_values)

    # First pass: worker status + memory (layer shares attached after scheduling).
    machines = []
    for peer in peers:
        item = dict(peer)
        item["online"] = bool(peer.get("online"))
        item["tailscale_online"] = bool(peer.get("tailscale_online", peer.get("online")))
        item["lan_online"] = bool(peer.get("lan_online", False))
        item["ram_total"] = None
        item["ram_free"] = None
        item["cores"] = None
        item["disk_total"] = None
        item["disk_free"] = None
        item["worker"] = None
        item["layer_share"] = None
        item["layer_parts"] = []
        item["layer_predicted"] = None
        item["layer_actual"] = None
        item["layer_actual_parts"] = []
        item["mobile"] = is_mobile_os(peer.get("os")) or peer["name"] == PHONE_NAME
        item["probe_blocked"] = False
        item["inference_member"] = False
        item["serving"] = False
        item["active_member"] = False
        item["gpus"] = []
        item["devices"] = []
        hits = live_by_name.get(peer["name"]) or live_by_ip.get(peer["ip"]) or []
        peer_active_eps = _active_endpoints_for_peer(peer, active_ctx)
        is_active_placement = bool(peer_active_eps)

        known_eps: set[str] = set()

        def remember_endpoint(value: object) -> None:
            text = str(value or "").strip()
            if text:
                known_eps.add(_normalized_endpoint(text))

        for endpoint in peer_active_eps:
            remember_endpoint(endpoint)
        name = str(peer.get("name") or "")
        if name:
            remember_endpoint(LAYER_ENDPOINTS.get(name))
        if PC_NAME and name == PC_NAME:
            remember_endpoint(PC_ENDPOINT)
        if SERVER_NAME and name == SERVER_NAME:
            remember_endpoint(SERVER_ENDPOINT)
            if SERVER_PROBE_HOST:
                remember_endpoint(f"{SERVER_PROBE_HOST}:{SERVER_PROBE_PORT}")
        if PHONE_NAME and name == PHONE_NAME:
            remember_endpoint(PHONE_ENDPOINT)
        for row in hits:
            remember_endpoint(row.get("endpoint"))
        peer_hosts = {
            str(value or "").strip().strip("[]").lower()
            for value in (peer.get("ip"), peer.get("lan_ip"), peer.get("tailscale_ip"))
            if str(value or "").strip()
        }
        for endpoint_norm in by_endpoint_norm:
            parsed = endpoint_host_port(endpoint_norm)
            if parsed and parsed[0].strip("[]").lower() in peer_hosts:
                remember_endpoint(endpoint_norm)

        if PC_NAME and peer["name"] == PC_NAME:
            # The dashboard may run on Linux while observing a remote Windows
            # PC over LAN. Never attribute the coordinator's local RAM to that
            # remote row; use the PC RPC pools instead. Windows-hosted
            # dashboards retain the historical local metrics path.
            pc_devs = normalized_devices_for([PC_ENDPOINT, *peer_active_eps])
            if not pc_devs and os.name != "nt":
                pc_devs = _devices_for_ip(by_endpoint, "127.0.0.1")
            if not pc_devs:
                pc_devs = normalized_devices_for(known_eps)
            for dev in pc_devs:
                remember_endpoint(dev.get("endpoint"))
            if os.name == "nt" and local_total:
                item["ram_total"] = local_total
                item["ram_free"] = local_free
                item["cores"] = os.cpu_count()
                item["gpus"] = gpus
                item["memory_source"] = "local_memory"
                item["resource_observed_at"] = local_memory_observed_at
                if pc_devs:
                    item["devices"] = [_device_public_row(d) for d in pc_devs]
            else:
                _apply_resource_telemetry(item, pc_devs, active_ctx=active_ctx)
            if not item.get("gpus") and item.get("devices"):
                item["gpus"] = _gpu_descriptors_from_device_rows(item["devices"])
            registry_row = _fresh_registry_row_for_peer(peer, registry_rows)
            os_memory = _registry_row_memory(registry_row)
            if os_memory is not None:
                if os_memory.get("total_mib"):
                    item["ram_total"] = int(float(os_memory["total_mib"]) * 1024 * 1024)
                item["ram_free"] = int(float(os_memory["available_mib"]) * 1024 * 1024)
                item["memory_source"] = "worker_registry"
                item["resource_observed_at"] = os_memory.get("observed_at")
                item["memory_reserve_mib"] = os_memory.get("reserve_mib")
            local_hits = [row for row in hits if row["endpoint"].startswith("127.0.0.1:")]
            item.update(
                local_pc_worker_status(
                    peer.get("tailscale_online", peer["online"]),
                    PC_ENDPOINT,
                    pc_rpc,
                    bool(local_hits or (hits if is_active_placement else [])),
                )
            )
            # Keep the selected transport's online state separate from the
            # Tailscale peer presence reported above.
            item["online"] = bool(peer.get("online"))
            item["lan_online"] = bool(peer.get("lan_online"))
        elif SERVER_NAME and peer["name"] == SERVER_NAME:
            server_devs = normalized_devices_for(
                [SERVER_ENDPOINT, *peer_active_eps, *known_eps]
            )
            if not server_devs and SERVER_ENDPOINT:
                server_devs = by_endpoint.get(SERVER_ENDPOINT, [])
            for dev in server_devs:
                remember_endpoint(dev.get("endpoint"))
            srv_has_telemetry = bool(srv.get("ok") or srv.get("total"))
            if srv_has_telemetry:
                item["ram_total"] = srv["total"]
                item["ram_free"] = srv["free"]
                item["cores"] = srv["cores"]
                item["disk_total"] = srv["disk_total"]
                item["disk_free"] = srv["disk_free"]
                item["memory_source"] = "server_stats"
                item["resource_observed_at"] = server_stats_observed_at
                if server_devs:
                    item["devices"] = [_device_public_row(d) for d in server_devs]
                srv_gpus = srv.get("gpus") or []
                if srv_gpus and not all(g.get("note") for g in srv_gpus):
                    item["gpus"] = srv_gpus
                elif server_devs:
                    small = [
                        d for d in server_devs
                        if 0 < int(d.get("total_mib") or 0) < 8000
                    ]
                    if small:
                        item["gpus"] = [
                            {
                                "name": "GPU",
                                "total": int(d["total_mib"]) * 1024 * 1024,
                                "free": int(d["free_mib"]) * 1024 * 1024,
                            }
                            for d in small
                        ]
                    else:
                        item["gpus"] = srv_gpus or _gpu_descriptors_from_device_rows(item["devices"]) or [{
                            "name": "GTX 960M",
                            "total": None,
                            "free": None,
                            "note": "Driver is installed, but nvidia-smi did not answer.",
                        }]
                else:
                    item["gpus"] = srv_gpus or _gpu_descriptors_from_device_rows(item["devices"]) or [{
                        "name": "GTX 960M",
                        "total": None,
                        "free": None,
                        "note": "Driver is installed, but nvidia-smi did not answer.",
                    }]
            else:
                _apply_resource_telemetry(item, server_devs, active_ctx=active_ctx)
                if not item.get("gpus"):
                    item["gpus"] = _gpu_descriptors_from_device_rows(item["devices"]) or [{
                        "name": "GTX 960M",
                        "total": None,
                        "free": None,
                        "note": "Driver is installed, but nvidia-smi did not answer.",
                    }]
            listening = any(
                f":{SERVER_PROBE_PORT}" in ln or ":50053" in ln
                for ln in srv.get("listeners", [])
            )
            non_placement_endpoint = any(
                row.get("observation_source") != "verified_placement"
                for row in by_endpoint.get(SERVER_ENDPOINT, [])
            )
            item["worker"] = (
                "up"
                if server_rpc or listening or hits or non_placement_endpoint
                else "down"
            )
        elif item["mobile"]:
            mdns_row = mdns_by_ip.get(str(peer.get("ip") or "")) or mdns_by_ip.get(
                str(peer.get("lan_ip") or "")
            )
            fresh_mdns = mdns_row if mdns_row and not mdns_row.get("stale") else None
            item["worker"] = "up" if (hits or (fresh_mdns and peer["online"])) else ("down" if peer["online"] else None)
            devs = _devices_for_ip(by_endpoint, peer["ip"])
            if not devs and peer["ip"] == PHONE_PROBE_HOST:
                devs = by_endpoint.get(PHONE_ENDPOINT, [])
            if not devs:
                devs = normalized_devices_for(known_eps)
            source_device = devs[0] if devs else None
            if source_device:
                # Prefer corrected RPC free (PrivateLM-style available); fall
                # back to estimating from this peer's OS if raw heap leaked through.
                total_mib = int(source_device.get("total_mib") or 0)
                free_mib = int(source_device.get("free_mib") or 0)
                if (
                    source_device.get("allocatable_mib") is not None
                    and item.get("allocatable_mib") is None
                ):
                    item["allocatable_mib"] = source_device.get("allocatable_mib")
                    item["allocatable_mib_source"] = source_device.get(
                        "allocatable_mib_source"
                    ) or "rpc_row"
                free_mib = estimate_mobile_available_mib(
                    total_mib, free_mib, peer.get("os")
                )
                item["ram_total"] = total_mib * 1024 * 1024
                item["ram_free"] = free_mib * 1024 * 1024
                if source_device.get("free_mib_raw") is not None:
                    item["ram_free_raw"] = int(source_device["free_mib_raw"]) * 1024 * 1024
                item["memory_source"] = source_device.get("memory_source") or "rpc_free"
                if source_device.get("observed_at"):
                    item["resource_observed_at"] = source_device.get("observed_at")
            _apply_mobile_telemetry(item, peer, mdns_row, registry_rows)
            registry_row = _fresh_registry_row_for_peer(peer, registry_rows, mdns_row)
            telemetry_candidates = [
                _iso_timestamp((fresh_mdns or {}).get("last_seen")),
                _iso_timestamp(
                    (registry_row or {}).get("last_heartbeat_at")
                    or (registry_row or {}).get("updated_at")
                ),
            ]
            telemetry_candidates = [value for value in telemetry_candidates if value]
            if telemetry_candidates:
                item["_telemetry_observed_at"] = max(telemetry_candidates)
            # Always emit one unified device row for mobile workers.  The
            # unified memory pool is counted once; RPC heap and mDNS/registry
            # telemetry describe the same physical RAM, never separate sums.
            source_endpoint = (
                (source_device or {}).get("endpoint")
                or (PHONE_ENDPOINT if PHONE_ENDPOINT and _normalized_endpoint(PHONE_ENDPOINT) in known_eps else None)
                or (next(iter(sorted(known_eps)), None) if known_eps else None)
                or (
                    f"{peer.get('ip')}:{(mdns_row or {}).get('port')}"
                    if peer.get("ip") and (mdns_row or {}).get("port")
                    else None
                )
                or peer.get("endpoint")
                or peer.get("ip")
                or ""
            )
            if source_device:
                unified = _device_public_row(source_device)
            else:
                unified = {"endpoint": source_endpoint, "total": None, "free": None, "kind": "phone"}
            unified["endpoint"] = source_endpoint or unified.get("endpoint")
            unified["kind"] = "phone"
            unified["mobile"] = True
            unified["unified"] = True
            if not unified.get("device_key"):
                unified["device_key"] = (
                    f"phone|{item.get('worker_id') or peer.get('name') or source_endpoint}"
                )
            if item.get("ram_total") is not None:
                unified["total"] = int(item["ram_total"])
            if item.get("ram_free") is not None:
                unified["free"] = int(item["ram_free"])
            if unified.get("total") is not None and unified.get("total_mib") is None:
                unified["total_mib"] = int(float(unified["total"]) / (1024 * 1024))
            if unified.get("free") is not None and unified.get("free_mib") is None:
                unified["free_mib"] = int(float(unified["free"]) / (1024 * 1024))
            if item.get("memory_source"):
                unified["memory_source"] = item.get("memory_source")
            if not unified.get("observed_at") and item.get("resource_observed_at"):
                unified["observed_at"] = item.get("resource_observed_at")
            item["devices"] = [unified]
        else:
            if hits:
                item["worker"] = "up"
            elif peer["online"]:
                item["worker"] = "down"
            extra_devs = normalized_devices_for(known_eps)
            if not extra_devs:
                extra_devs = _devices_for_ip(by_endpoint, peer["ip"])
            if extra_devs:
                _apply_resource_telemetry(item, extra_devs, active_ctx=active_ctx)

        raw_online_before = bool(item.get("online"))
        raw_worker_before = item.get("worker")
        if is_active_placement:
            item["online"] = True
            item["worker"] = "up"
            item["probe_blocked"] = not (
                raw_online_before and raw_worker_before == "up"
            )
            item["worker_diagnostic"] = None if item["probe_blocked"] else item.get("worker_diagnostic")
        item["_reconcile_active_endpoints"] = list(peer_active_eps)
        item["_reconcile_endpoints"] = sorted(known_eps)
        machines.append(item)

    # Materialize an active placed endpoint that has no inventory peer row
    # (for example Tailscale/LAN inventory itself was temporarily unavailable).
    if active_ctx.get("active"):
        matched_active: set[str] = set()
        for item in machines:
            matched_active.update(item.get("_reconcile_active_endpoints") or [])
        raw_by_norm = {
            _normalized_endpoint(raw): raw
            for raw in active_ctx.get("raw_endpoints") or []
            if str(raw or "").strip()
        }
        for endpoint_norm in active_ctx.get("endpoints") or []:
            if endpoint_norm in matched_active:
                continue
            raw_endpoint = raw_by_norm.get(endpoint_norm) or endpoint_norm
            parsed = endpoint_host_port(raw_endpoint)
            host = parsed[0] if parsed else raw_endpoint
            if PC_ENDPOINT and _normalized_endpoint(PC_ENDPOINT) == endpoint_norm:
                machine_name = PC_NAME or "pc"
                os_name = "windows"
            elif SERVER_ENDPOINT and _normalized_endpoint(SERVER_ENDPOINT) == endpoint_norm:
                machine_name = SERVER_NAME or "server"
                os_name = "linux"
            elif os.name != "nt" and endpoint_norm.endswith(f":{SERVER_PROBE_PORT}"):
                machine_name = SERVER_NAME or host
                os_name = "linux"
            else:
                machine_name = host
                os_name = ""
            item = {
                "name": machine_name,
                "ip": host,
                "host": host,
                "os": os_name,
                "online": True,
                "lan_online": False,
                "tailscale_online": False,
                "transport": "placement",
                "status": "active verified placement",
                "role": peer_role(machine_name, os_name),
                "unit_title": unit_title(machine_name, os_name),
                "ram_total": None,
                "ram_free": None,
                "cores": None,
                "disk_total": None,
                "disk_free": None,
                "worker": "up",
                "layer_share": None,
                "layer_parts": [],
                "layer_predicted": None,
                "layer_actual": None,
                "layer_actual_parts": [],
                "mobile": is_mobile_os(os_name) or machine_name == PHONE_NAME,
                "probe_blocked": True,
                "inference_member": False,
                "serving": False,
                "active_member": False,
                "gpus": [],
                "devices": [],
                "_telemetry_observed_at": None,
                "_reconcile_active_endpoints": [endpoint_norm],
                "_reconcile_endpoints": [endpoint_norm],
            }
            devs = by_endpoint_norm.get(endpoint_norm, [])
            _apply_resource_telemetry(item, devs, active_ctx=active_ctx)
            if not item.get("gpus"):
                item["gpus"] = []
            machines.append(item)
            matched_active.add(endpoint_norm)

    names_by_endpoint: dict[str, str] = {}
    for item in machines:
        for endpoint_norm in item.get("_reconcile_active_endpoints") or []:
            names_by_endpoint.setdefault(endpoint_norm, str(item.get("name") or endpoint_norm))
    _ensure_active_worker_membership(active_ctx, names_by_endpoint)
    if not active_ctx.get("active") and not llama.get("running"):
        # A stopped/unloaded coordinator has no active inference members.
        # Demote stale ladder entries so the UI does not show a serving worker
        # while no model is running.
        for existing in worker_states.snapshot():
            ep = str(existing.get("endpoint") or "")
            if not ep:
                continue
            if worker_states.is_explicitly_qualified(existing):
                continue
            if existing.get("inference_member") or existing.get("serving"):
                try:
                    worker_states.standby(
                        ep,
                        name=existing.get("name"),
                        detail="standby: no active verified placement",
                    )
                except (ValueError, RuntimeError):
                    continue

    online_endpoints = _online_worker_endpoints(machines, rpc)
    if active_ctx.get("active"):
        online_endpoints |= set(active_ctx.get("endpoints") or [])
    model_mib = _model_size_mib(schedule_model)
    coordinator_memory = _coordinator_memory_evidence(local_total, local_free)
    available_for_model_bytes: int | None = None
    excluded_devices: list[dict] = []
    schedule_plan: dict | None = None
    placement_preview: dict | None = None

    split_by_endpoint: dict[str, list[dict]] = {}
    if schedule_model:
        placement_preview = build_placement_preview(
            schedule_model,
            rpc_devices=rpc,
            online_endpoints=online_endpoints,
            phone_hosts=phone_hosts,
            mode=schedule_mode,
            ctx=schedule_ctx,
            auto_distribute=auto_distribute,
            coordinator_memory=coordinator_memory,
        )
        candidate_plan = placement_preview.get("plan")
        schedule_plan = candidate_plan if isinstance(candidate_plan, dict) else None
        excluded_devices = list(
            placement_preview.get("excluded")
            or (schedule_plan or {}).get("excluded")
            or []
        )
        if isinstance(schedule_plan, dict) and schedule_plan.get("ok"):
            try:
                available_for_model_bytes = int(
                    float(schedule_plan.get("have_mib") or 0) * 1024 * 1024
                )
            except (TypeError, ValueError):
                available_for_model_bytes = None
            for dev in schedule_plan.get("devices") or []:
                if isinstance(dev, dict) and dev.get("endpoint"):
                    split_by_endpoint.setdefault(dev["endpoint"], []).append(dev)

    if isinstance(schedule_plan, dict):
        _correct_pool_kinds_in_rows(schedule_plan.get("devices"))
        _correct_pool_kinds_in_rows(schedule_plan.get("excluded"))
        excluded_devices = list(schedule_plan.get("excluded") or excluded_devices)
    if placement_excluded_devices:
        excluded_devices = _merge_excluded_rows(
            excluded_devices, placement_excluded_devices
        )
        if isinstance(schedule_plan, dict):
            schedule_plan = dict(schedule_plan)
            schedule_plan["excluded"] = _merge_excluded_rows(
                list(schedule_plan.get("excluded") or []),
                placement_excluded_devices,
            )
            excluded_devices = list(schedule_plan["excluded"])

    active_endpoint_norms = (
        set(active_ctx.get("endpoints") or []) if active_ctx.get("active") else set()
    )

    def candidate_list_devices(endpoint: str) -> list[dict]:
        parsed = endpoint_host_port(endpoint)
        is_phone = bool(parsed and parsed[0] in phone_hosts)
        endpoint_norm = _normalized_endpoint(endpoint)
        if active_ctx.get("active"):
            if endpoint_norm in active_endpoint_norms:
                return []
            # Active core endpoints share one occupied RPC session; reuse
            # cached probe rows instead of blocking a second handshake. Phones
            # are independent RPC servers and can still be probed directly so
            # explicit qualification evidence is not quarantined by a refresh.
            if not is_phone:
                return [
                    row
                    for row in by_endpoint_norm.get(endpoint_norm, [])
                    if row.get("observation_source") == "rpc_probe"
                ]
        return _list_rpc_devices(endpoint, timeout=8)

    workers_status = build_workers_status(
        collect_candidates(
            live=live,
            configured=configured_rpc_endpoints(),
            rpc_devices=rpc,
            named_endpoints=LAYER_ENDPOINTS,
        ),
        port_open=port_open,
        list_devices=candidate_list_devices,
        llama=llama,
        inference_active=inference_active_count(),
    )
    for row in workers_status:
        endpoint_value = str(row.get("endpoint") or "")
        endpoint_norm = _normalized_endpoint(endpoint_value)
        failure = rpc_probe_failures.get(endpoint_norm)
        ladder_row = worker_states.get_worker(endpoint_value) if endpoint_value else None
        qualification = (
            ladder_row.get("qualification")
            if isinstance(ladder_row, Mapping)
            and isinstance(ladder_row.get("qualification"), Mapping)
            else None
        )
        candidates: list[Mapping | None] = []
        parsed_endpoint = endpoint_host_port(endpoint_value)
        host_name = (parsed_endpoint[0] if parsed_endpoint else "").strip("[]").lower()
        for mdns_row in mdns_rows:
            if not isinstance(mdns_row, Mapping):
                continue
            row_ip = str(mdns_row.get("ip") or "").strip().strip("[]").lower()
            row_port = mdns_row.get("port")
            if host_name and row_ip == host_name:
                if parsed_endpoint is None or row_port in (None, "") or str(row_port) == str(parsed_endpoint[1]):
                    candidates.append(_mdns_protocol_candidate(mdns_row))
        if endpoint_value:
            for registry_row in registry_rows or []:
                if not isinstance(registry_row, Mapping):
                    continue
                endpoints = registry_row.get("endpoints") if isinstance(registry_row.get("endpoints"), Mapping) else {}
                reg_values = {
                    _normalized_endpoint(str(value or ""))
                    for value in (
                        endpoints.get("rpc"),
                        endpoints.get("lan"),
                        endpoints.get("tailscale"),
                        registry_row.get("endpoint"),
                    )
                    if str(value or "").strip()
                }
                reg_host = str(registry_row.get("device_id") or registry_row.get("name") or "").strip().lower()
                if endpoint_norm in reg_values or (host_name and reg_host == host_name):
                    candidates.append(_registry_protocol_candidate(registry_row))
        if isinstance(qualification, Mapping):
            qual_proto = qualification.get("protocol")
            if isinstance(qual_proto, Mapping):
                candidates.append(
                    _protocol_candidate_from_mapping(
                        {**dict(qual_proto), "protocol_source": "qualification", "source": "qualification"},
                        default_source="qualification",
                        fresh=True,
                    )
                )
        if isinstance(failure, Mapping):
            candidates.append(_probe_failure_protocol_candidate(failure))
        if isinstance(row.get("protocol"), Mapping):
            candidates.append(
                _protocol_candidate_from_mapping(
                    row.get("protocol"),
                    default_source=str(row.get("protocol_source") or "state"),
                )
            )
        resolved = _resolve_protocol_evidence(
            candidates,
            expected_protocol=row.get("expected_protocol"),
        )
        failure_applies = bool(
            isinstance(failure, Mapping)
            and _rpc_probe_failure_fresh(failure)
            and resolved.get("fresh") is True
            and str(resolved.get("protocol_source") or "") == "probe_output"
        )
        if endpoint_value and resolved.get("fresh") and resolved.get("compatible") is True:
            if str(resolved.get("protocol_source") or "") in {"mdns", "worker_registry", "probe_output"}:
                _clear_superseded_probe_failure(endpoint_value, resolved)
        if failure_applies:
            row["probe_failure"] = dict(failure)
            if row.get("state") in {WATCHDOG_HANDSHAKE_FAILED, "DEGRADED", "FAILED"}:
                if row.get("state") == WATCHDOG_HANDSHAKE_FAILED or not row.get("detail"):
                    row["detail"] = str(
                        failure.get("reason") or failure.get("detail") or row.get("detail")
                    )
        _apply_resolved_protocol(row, resolved)
        lifecycle = describe_worker_lifecycle(
            row,
            failure=failure if failure_applies else None,
        )
        row["lifecycle"] = lifecycle
        row["lifecycle_stage"] = lifecycle.get("lifecycle_stage")
        lifecycle_protocol = lifecycle.get("protocol") if isinstance(lifecycle.get("protocol"), Mapping) else resolved
        row["protocol"] = dict(lifecycle_protocol)
        row["protocol_source"] = row["protocol"].get("protocol_source") or row.get("protocol_source")
        row["protocol_fresh"] = bool(row["protocol"].get("fresh", row.get("protocol_fresh")))
        row["protocol_observed_at"] = row["protocol"].get("observed_at") or row["protocol"].get("protocol_observed_at") or row.get("protocol_observed_at")
        row["protocol_status"] = lifecycle.get("protocol_status")
        row["qualified"] = lifecycle.get("qualified")
        row["participation"] = lifecycle.get("participation")
        row["exclusion_reason"] = lifecycle.get("exclusion_reason")
        row["excluded"] = lifecycle.get("excluded")
        if isinstance(qualification, Mapping):
            if not isinstance(row.get("qualification"), Mapping):
                row["qualification"] = dict(qualification)
            if qualification.get("gates") is not None:
                row["qualification_gates"] = qualification.get("gates")
    worker_rows_by_norm: dict[str, list[dict]] = {}
    for row in workers_status:
        endpoint = row.get("endpoint")
        if endpoint:
            worker_rows_by_norm.setdefault(_normalized_endpoint(str(endpoint)), []).append(row)
    ladder_by_norm: dict[str, dict] = {}
    for row in worker_states.snapshot():
        endpoint = row.get("endpoint")
        if endpoint:
            ladder_by_norm[_normalized_endpoint(str(endpoint))] = row

    for item in machines:
        active_eps = set(item.pop("_reconcile_active_endpoints", []) or [])
        machine_eps = set(item.pop("_reconcile_endpoints", []) or [])
        machine_eps |= active_eps
        # Include fresh mDNS/registry/failure endpoints that match this machine's
        # hosts even when no RPC probe row was materialized.
        machine_hosts = {
            str(item.get(key) or "").strip().strip("[]").lower()
            for key in ("ip", "host", "lan_ip", "tailscale_ip")
            if str(item.get(key) or "").strip()
        }
        for endpoint_norm in list(by_endpoint_norm) + list(rpc_probe_failures):
            parsed_ep = endpoint_host_port(endpoint_norm)
            ep_host = parsed_ep[0].strip("[]").lower() if parsed_ep else ""
            if ep_host and ep_host in machine_hosts:
                machine_eps.add(endpoint_norm)
        mdns_match_for_eps = mdns_by_ip.get(str(item.get("ip") or "")) or mdns_by_ip.get(
            str(item.get("lan_ip") or "")
        )
        if isinstance(mdns_match_for_eps, Mapping):
            mdns_ip = str(mdns_match_for_eps.get("ip") or "").strip()
            mdns_port = mdns_match_for_eps.get("port")
            if mdns_ip and isinstance(mdns_port, (int, float)) and int(mdns_port) > 0:
                machine_eps.add(_normalized_endpoint(f"{mdns_ip}:{int(mdns_port)}"))
        matching_worker_rows = [
            row for endpoint_norm in machine_eps for row in worker_rows_by_norm.get(endpoint_norm, [])
        ]
        matching_ladder = [
            ladder_by_norm[endpoint_norm]
            for endpoint_norm in machine_eps
            if endpoint_norm in ladder_by_norm
        ]
        active_verified = bool(
            active_ctx.get("active")
            and (active_eps or machine_eps & set(active_ctx.get("endpoints") or []))
        )
        if active_verified:
            item["online"] = True
            item["worker"] = "up"
            # A verified active placement proves the data plane is reachable
            # even when a separate discovery/health probe is blocked or
            # timing out (common for a Windows worker during inference).
            if not item.get("lan_online"):
                item["lan_online_source"] = "verified_placement"
            item["lan_online"] = True
            if any(row.get("probe_blocked") for row in matching_worker_rows):
                item["probe_blocked"] = True
            item["inference_member"] = True
            item["serving"] = True
            item["active_member"] = True
        else:
            if active_ctx.get("active"):
                inference_member = False
                serving = False
            else:
                inference_member = any(row.get("inference_member") for row in matching_worker_rows) or any(
                    row.get("inference_member") for row in matching_ladder
                )
                serving = any(row.get("serving") for row in matching_worker_rows) or any(
                    row.get("serving") for row in matching_ladder
                )
            item["inference_member"] = bool(inference_member)
            item["serving"] = bool(serving)
            item["active_member"] = False
            if any(row.get("probe_blocked") for row in matching_worker_rows):
                item["probe_blocked"] = True

        # Per-component observed timestamps (no fabricated values).
        placement_observed = placement_observed_iso if active_verified else None
        rpc_candidates = [
            _iso_timestamp(row.get("observed_at"))
            for endpoint_norm in machine_eps
            for row in by_endpoint_norm.get(endpoint_norm, [])
            if row.get("observation_source") in {"rpc_probe", "rpc_cache"}
            and _iso_timestamp(row.get("observed_at"))
        ]
        rpc_observed = max(rpc_candidates) if rpc_candidates else None
        probe_candidates = [
            _iso_timestamp(row.get("last_ok"))
            for row in matching_worker_rows
            if _iso_timestamp(row.get("last_ok"))
        ]
        probe_candidates.extend(
            _iso_timestamp(row.get("last_ok_at"))
            for row in matching_ladder
            if _iso_timestamp(row.get("last_ok_at"))
        )
        probe_observed = max(probe_candidates) if probe_candidates else None
        if item.get("_telemetry_observed_at"):
            telemetry_observed = _iso_timestamp(item.get("_telemetry_observed_at"))
        elif item.get("resource_observed_at") and item.get("memory_source") != "verified_placement":
            telemetry_observed = _iso_timestamp(item.get("resource_observed_at"))
        elif SERVER_NAME and item.get("name") == SERVER_NAME:
            telemetry_observed = server_stats_observed_at
        elif PC_NAME and item.get("name") == PC_NAME and os.name == "nt":
            telemetry_observed = local_memory_observed_at
        else:
            telemetry_observed = None
        memory_observed = _iso_timestamp(item.get("resource_observed_at")) or telemetry_observed
        freshness = {
            "placement_observed_at": placement_observed,
            "rpc_observed_at": rpc_observed,
            "probe_observed_at": probe_observed,
            "telemetry_observed_at": telemetry_observed,
            "memory_observed_at": memory_observed,
            "active_member": active_verified,
            "inference_member": bool(item.get("inference_member")),
            "serving": bool(item.get("serving")),
            "probe_blocked": bool(item.get("probe_blocked")),
        }
        if active_verified:
            device_state_name = "serving"
        elif item.get("online") and item.get("mobile") and item.get("worker") != "up":
            device_state_name = "candidate"
        elif item.get("online") and item.get("mobile") and not item.get("serving"):
            device_state_name = "candidate"
        elif item.get("online") and item.get("worker") == "up":
            device_state_name = "serving" if item.get("serving") and llama.get("running") else "standby"
        else:
            device_state_name = "offline"
        item["standby"] = device_state_name == "standby"
        item["candidate"] = device_state_name == "candidate"
        item["offline"] = device_state_name == "offline"
        item["freshness"] = freshness

        primary_failure = next(
            (
                rpc_probe_failures[norm]
                for norm in sorted(machine_eps)
                if norm in rpc_probe_failures
            ),
            None,
        )
        primary_ladder = matching_ladder[0] if matching_ladder else None
        ladder_state = str((primary_ladder or {}).get("state") or "") or None
        # Resolve protocol evidence by authoritative source priority:
        # fresh mDNS > fresh authenticated registry telemetry > direct probe
        # output > qualification/state fallback.  Stale cached probe failures
        # must never override fresh compatible evidence.
        protocol_candidates: list[Mapping | None] = []
        mdns_machine_row = mdns_by_ip.get(str(item.get("ip") or "")) or mdns_by_ip.get(
            str(item.get("lan_ip") or "")
        )
        if isinstance(mdns_machine_row, Mapping):
            protocol_candidates.append(_mdns_protocol_candidate(mdns_machine_row))
        registry_machine_row = _fresh_registry_row_for_peer(
            item, registry_rows, mdns_machine_row if isinstance(mdns_machine_row, Mapping) else None
        )
        if isinstance(registry_machine_row, Mapping):
            protocol_candidates.append(_registry_protocol_candidate(registry_machine_row))
        for row in matching_worker_rows:
            if isinstance(row.get("protocol"), Mapping):
                protocol_candidates.append(
                    _protocol_candidate_from_mapping(
                        row.get("protocol"),
                        default_source=str(row.get("protocol_source") or "state"),
                    )
                )
        for endpoint_norm in sorted(machine_eps):
            for row in by_endpoint_norm.get(endpoint_norm, []):
                if isinstance(row.get("protocol"), Mapping):
                    protocol_candidates.append(
                        _protocol_candidate_from_mapping(
                            row.get("protocol"),
                            default_source=str(row.get("protocol_source") or "state"),
                        )
                    )
        for ladder_row in matching_ladder:
            qual = ladder_row.get("qualification") if isinstance(ladder_row, Mapping) else None
            if isinstance(qual, Mapping) and isinstance(qual.get("protocol"), Mapping):
                protocol_candidates.append(
                    _protocol_candidate_from_mapping(
                        {**dict(qual["protocol"]), "protocol_source": "qualification", "source": "qualification"},
                        default_source="qualification",
                        fresh=True,
                    )
                )
        if isinstance(primary_failure, Mapping):
            protocol_candidates.append(_probe_failure_protocol_candidate(primary_failure))
        if isinstance(item.get("protocol"), Mapping):
            protocol_candidates.append(
                _protocol_candidate_from_mapping(
                    item.get("protocol"),
                    default_source=str(item.get("protocol_source") or "state"),
                )
            )
        resolved_machine_protocol = _resolve_protocol_evidence(
            protocol_candidates,
            expected_protocol=item.get("expected_protocol"),
        )
        if (
            resolved_machine_protocol.get("fresh") is True
            and resolved_machine_protocol.get("compatible") is True
            and resolved_machine_protocol.get("mismatch") is False
            and str(resolved_machine_protocol.get("protocol_source") or "")
            in {"mdns", "worker_registry", "probe_output"}
        ):
            _clear_rpc_probe_failures(sorted(machine_eps))
            if str(resolved_machine_protocol.get("protocol_source") or "") != "probe_output":
                primary_failure = None
        effective_failure = (
            primary_failure
            if isinstance(primary_failure, Mapping)
            and _rpc_probe_failure_fresh(primary_failure)
            and resolved_machine_protocol.get("fresh") is True
            and str(resolved_machine_protocol.get("protocol_source") or "") == "probe_output"
            else None
        )
        lifecycle_machine = dict(item)
        worker_qualification = next(
            (
                row.get("qualification")
                for row in matching_worker_rows
                if isinstance(row.get("qualification"), Mapping)
            ),
            None,
        )
        if worker_qualification is None and isinstance(primary_ladder, Mapping):
            ladder_qualification = primary_ladder.get("qualification")
            if isinstance(ladder_qualification, Mapping):
                worker_qualification = ladder_qualification
        if isinstance(worker_qualification, Mapping):
            lifecycle_machine["qualification"] = dict(worker_qualification)
            if not isinstance(item.get("qualification"), Mapping):
                item["qualification"] = dict(worker_qualification)
            if worker_qualification.get("gates") is not None:
                item["qualification_gates"] = worker_qualification.get("gates")
        _apply_resolved_protocol(lifecycle_machine, resolved_machine_protocol)
        lifecycle_machine["serving"] = bool(item.get("serving")) or active_verified
        lifecycle_machine["standby"] = device_state_name == "standby"
        lifecycle_machine["device_state"] = device_state_name
        lifecycle_machine["active_member"] = active_verified
        mobile_machine = bool(item.get("mobile") or is_mobile_os(item.get("os")))
        effective_ladder = ladder_state if mobile_machine else (
            worker_states.QUARANTINED if ladder_state == worker_states.QUARANTINED else None
        )
        if active_verified and not (effective_failure and effective_failure.get("mismatch")):
            # Verified active placement is operational qualification evidence
            # (including mobile workers whose advisory qualification metadata
            # may still be blank). Keep explicit protocol mismatches excluded.
            lifecycle_machine["qualified"] = True
            lifecycle_machine["rpc_compatible"] = True
            lifecycle_machine["memory_verified"] = True
        elif (
            not mobile_machine
            and item.get("online")
            and item.get("worker") == "up"
            and ladder_state != worker_states.QUARANTINED
        ):
            lifecycle_machine["qualified"] = True
        lifecycle = describe_machine_lifecycle(
            lifecycle_machine,
            ladder_state=effective_ladder,
            failure=effective_failure,
        )
        item["lifecycle"] = lifecycle
        item["lifecycle_stage"] = lifecycle.get("lifecycle_stage")
        item["lifecycle_stages"] = list(lifecycle.get("stages") or [])
        lifecycle_protocol = lifecycle.get("protocol") if isinstance(lifecycle.get("protocol"), Mapping) else resolved_machine_protocol
        _apply_resolved_protocol(item, lifecycle_protocol)
        item["protocol_source"] = lifecycle_protocol.get("protocol_source") or resolved_machine_protocol.get("protocol_source")
        item["protocol_fresh"] = bool(lifecycle_protocol.get("fresh", resolved_machine_protocol.get("fresh")))
        item["protocol_observed_at"] = lifecycle_protocol.get("observed_at") or lifecycle_protocol.get("protocol_observed_at") or resolved_machine_protocol.get("protocol_observed_at")
        item["protocol_status"] = lifecycle.get("protocol_status")
        item["qualified"] = lifecycle.get("qualified")
        item["participation"] = lifecycle.get("participation")
        item["exclusion_reason"] = lifecycle.get("exclusion_reason")
        item["excluded"] = lifecycle.get("excluded")
        item["device_state"] = {
            "state": device_state_name,
            "online": bool(item.get("online")),
            "worker": item.get("worker"),
            "active_member": active_verified,
            "inference_member": bool(item.get("inference_member")),
            "serving": bool(item.get("serving")),
            "probe_blocked": bool(item.get("probe_blocked")),
            "standby": device_state_name == "standby",
            "candidate": device_state_name == "candidate",
            "offline": device_state_name == "offline",
            "memory_source": item.get("memory_source"),
            "resource_provenance": item.get("resource_provenance"),
            "telemetry_quality": item.get("telemetry_quality"),
            "observed_at": item.get("observed_at"),
            "allocatable_memory": item.get("allocatable_memory"),
            "physical_memory": item.get("physical_memory"),
            "system_available_memory": item.get("system_available_memory"),
            "worker_rss": item.get("worker_rss"),
            "worker_native_allocations": item.get("worker_native_allocations"),
            "worker_backend_cache": item.get("worker_backend_cache"),
            "lifecycle_stage": lifecycle.get("lifecycle_stage"),
            "qualified": lifecycle.get("qualified"),
            "participation": lifecycle.get("participation"),
            "exclusion_code": lifecycle.get("exclusion_code"),
            "exclusion_reason": lifecycle.get("exclusion_reason"),
            "protocol": {
                "detected": (lifecycle.get("protocol") or {}).get("detected"),
                "required": (lifecycle.get("protocol") or {}).get("required"),
                "status": (lifecycle.get("protocol") or {}).get("status"),
                "reason": (lifecycle.get("protocol") or {}).get("reason"),
                "source": (lifecycle.get("protocol") or {}).get("protocol_source") or (lifecycle.get("protocol") or {}).get("source"),
                "fresh": (lifecycle.get("protocol") or {}).get("fresh"),
                "observed_at": (lifecycle.get("protocol") or {}).get("observed_at"),
            },
            "protocol_source": item.get("protocol_source"),
            "protocol_fresh": item.get("protocol_fresh"),
            "protocol_observed_at": item.get("protocol_observed_at"),
            **freshness,
            "freshness": dict(freshness),
        }
        if item.get("qualification_gates") is not None:
            item["device_state"]["qualification_gates"] = item.get("qualification_gates")
        item.pop("_telemetry_observed_at", None)

    # Final mobile pass: gpus/devices depend on the post-overlay active worker
    # status and the unified measured memory pool (counted once).
    for item in machines:
        if item.get("mobile"):
            existing = [d for d in (item.get("devices") or []) if isinstance(d, dict)]
            source = existing[0] if existing else None
            if source is not None:
                unified = dict(source)
            else:
                endpoint = ""
                if PHONE_ENDPOINT and (
                    PHONE_NAME and item.get("name") == PHONE_NAME
                    or str(item.get("ip") or "") in str(PHONE_ENDPOINT)
                ):
                    endpoint = PHONE_ENDPOINT
                else:
                    endpoint = str(item.get("endpoint") or item.get("ip") or "")
                unified = {
                    "endpoint": endpoint,
                    "total": None,
                    "free": None,
                    "kind": "phone",
                }
            unified["kind"] = "phone"
            unified["mobile"] = True
            unified["unified"] = True
            if not unified.get("device_key"):
                unified["device_key"] = (
                    f"phone|{item.get('worker_id') or item.get('name') or unified.get('endpoint')}"
                )
            if item.get("ram_total") is not None:
                unified["total"] = int(item["ram_total"])
            if item.get("ram_free") is not None:
                unified["free"] = int(item["ram_free"])
            if unified.get("total") is not None and unified.get("total_mib") is None:
                unified["total_mib"] = int(float(unified["total"]) / (1024 * 1024))
            if unified.get("free") is not None and unified.get("free_mib") is None:
                unified["free_mib"] = int(float(unified["free"]) / (1024 * 1024))
            if item.get("memory_source"):
                unified["memory_source"] = item.get("memory_source")
            if item.get("allocatable_mib") is not None and unified.get("allocatable_mib") is None:
                unified["allocatable_mib"] = item.get("allocatable_mib")
                if item.get("allocatable_mib_source"):
                    unified["allocatable_mib_source"] = item.get("allocatable_mib_source")
            if item.get("resource_observed_at") and not unified.get("observed_at"):
                unified["observed_at"] = item.get("resource_observed_at")
            if isinstance(item.get("memory_contract"), Mapping):
                unified["memory_contract"] = dict(item.get("memory_contract") or {})
            for contract_key in _MOBILE_CONTRACT_ROW_KEYS + (
                "physical_memory_mib",
                "system_available_memory_mib",
                "worker_rss_mib",
                "worker_native_allocations_mib",
                "worker_backend_cache_mib",
                "allocatable_memory_mib",
            ):
                if item.get(contract_key) is not None:
                    unified[contract_key] = item.get(contract_key)
            if item.get("telemetry_quality") is not None:
                unified["telemetry_quality"] = item.get("telemetry_quality")
            if item.get("observed_at") is not None and unified.get("observed_at") is None:
                unified["observed_at"] = item.get("observed_at")
            item["telemetry_quality"] = item.get("telemetry_quality")
            item["devices"] = [unified]
            if item.get("worker") == "up":
                item["gpus"] = [{
                    "name": phone_gpu_label(item.get("os")),
                    "total": item.get("ram_total"),
                    "free": item.get("ram_free"),
                }]
            else:
                item["gpus"] = []
        item.setdefault("gpus", [])
        item.setdefault("devices", [])

    active_total_layers = sum(
        int(
            row.get("layers")
            or row.get("planned_layers")
            or 0
        )
        for row in active_selected_rows
    )
    actual_by_endpoint = _actual_shares_by_endpoint(llama)
    for item in machines:
        if active_ctx.get("active"):
            parts = _active_planned_parts_for_machine(
                item,
                active_selected_rows,
                active_total_layers,
            )
        else:
            parts = parts_for_peer(item, split_by_endpoint)
        attach_layer_allocation(item, parts, actual_by_endpoint=actual_by_endpoint)
        _finalize_machine_device_layers(
            item,
            active=bool(active_ctx.get("active")),
            selected_rows=active_selected_rows,
        )
        planned_layers = sum(
            int((part or {}).get("layers") or 0)
            for part in (item.get("layer_parts") or [])
            if isinstance(part, Mapping)
        )
        actual_layers = sum(
            int((part or {}).get("layers") or 0)
            for part in (item.get("layer_actual_parts") or [])
            if isinstance(part, Mapping)
        )
        memory_used_mib = sum(
            float((part or {}).get("memory_used_mib") or 0.0)
            for part in (item.get("layer_parts") or [])
            if isinstance(part, Mapping)
        )
        memory_available_mib = sum(
            float((part or {}).get("memory_available_mib") or 0.0)
            for part in (item.get("layer_parts") or [])
            if isinstance(part, Mapping)
        )
        item["planned_layers"] = planned_layers
        item["actual_layers"] = actual_layers if (item.get("layer_actual_parts") or []) else None
        item["memory_used_mib"] = memory_used_mib if (item.get("layer_parts") or []) else None
        item["memory_available_mib"] = (
            memory_available_mib if (item.get("layer_parts") or []) else None
        )
        if isinstance(item.get("device_state"), dict):
            item["device_state"].update(
                {
                    "planned_layers": item["planned_layers"],
                    "actual_layers": item["actual_layers"],
                    "memory_used_mib": item["memory_used_mib"],
                    "memory_available_mib": item["memory_available_mib"],
                    "devices": _device_state_inventory(item),
                }
            )

    # Online units first, then active workers, then name.
    machines.sort(
        key=lambda m: (
            0 if m.get("online") else 1,
            0 if m.get("worker") == "up" else 1 if m.get("worker") == "down" else 2,
            m.get("name") or "",
        )
    )

    known = [m for m in machines if m["online"] and m["ram_total"] and not m.get("gpu_only")]
    # Phone GPU pools are already stored as ram_*; never add them again here.
    discrete = [
        g
        for m in machines
        if not m.get("mobile") and not m.get("gpu_only")
        for g in m.get("gpus") or []
        if g.get("total") and not g.get("note")
    ]
    discrete_total = sum(g["total"] for g in discrete)
    discrete_free = sum(g["free"] or 0 for g in discrete)
    # Accelerator plate: discrete VRAM only (mobile unified RAM stays in collective memory).
    gpu_total = discrete_total
    gpu_free = discrete_free
    memory = cluster_memory_summary(
        machines,
        available_for_model_bytes=available_for_model_bytes,
    )
    try:
        kv_preview = float((schedule_plan or {}).get("kv_mib") or 64.0)
    except (TypeError, ValueError):
        kv_preview = 64.0
    plan_for_accounting = schedule_plan if isinstance(schedule_plan, dict) else {}
    if plan_for_accounting.get("total_weight_mib") is not None:
        model_weight_mib: float | None = float(plan_for_accounting["total_weight_mib"])
    elif plan_for_accounting.get("weight_mib") is not None:
        model_weight_mib = float(plan_for_accounting["weight_mib"])
    else:
        model_weight_mib = model_mib
    plan_model_sizes = plan_for_accounting.get("model_sizes")
    if not isinstance(plan_model_sizes, Mapping):
        plan_model_sizes = None
    coordinator_mapped_mib = 0.0
    try:
        coordinator_mapped_mib = float(
            plan_for_accounting.get("coordinator_mapped_mib") or 0.0
        )
    except (TypeError, ValueError):
        coordinator_mapped_mib = 0.0
    handshake_failed_eps = {
        str(row["endpoint"])
        for row in workers_status
        if row.get("state") == WATCHDOG_HANDSHAKE_FAILED and row.get("endpoint")
    }
    if active_ctx.get("active"):
        active_norm = set(active_ctx.get("endpoints") or [])
        handshake_failed_eps = {
            endpoint
            for endpoint in handshake_failed_eps
            if _normalized_endpoint(endpoint) not in active_norm
        }
    capacity_kwargs: dict = {
        "phone_hosts": phone_hosts,
        "online_endpoints": online_endpoints,
        "configured_endpoints": configured_rpc_endpoints(),
        "handshake_failed_endpoints": handshake_failed_eps,
        "kv_mib_total": kv_preview,
        "model_weight_mib": model_weight_mib,
    }
    if plan_model_sizes is not None or coordinator_mapped_mib > 0:
        capacity_kwargs["model_sizes"] = plan_model_sizes
        capacity_kwargs["coordinator_mapped_mib"] = coordinator_mapped_mib
        if isinstance(coordinator_memory, Mapping):
            capacity_kwargs["coordinator_available_mib"] = coordinator_memory.get(
                "available_mib"
            )
            capacity_kwargs["coordinator_total_mib"] = coordinator_memory.get(
                "total_mib"
            )
            capacity_kwargs["coordinator_source"] = str(
                coordinator_memory.get("source") or ""
            )
    memory_accounting = cluster_capacity(rpc, **capacity_kwargs).as_dict()
    memory_accounting["host_memory"] = host_memory_caps
    if isinstance(placement_preview, Mapping):
        placement_preview = _enrich_preview_capacity(placement_preview, memory_accounting)
        if placement_excluded_devices:
            placement_preview = dict(placement_preview)
            preview_excluded = _merge_excluded_rows(
                list(placement_preview.get("excluded") or []),
                placement_excluded_devices,
            )
            placement_preview["excluded"] = preview_excluded
            preview_plan = placement_preview.get("plan")
            if isinstance(preview_plan, Mapping):
                plan_copy = dict(preview_plan)
                plan_copy["excluded"] = _merge_excluded_rows(
                    list(plan_copy.get("excluded") or []),
                    placement_excluded_devices,
                )
                placement_preview["plan"] = plan_copy
    _correct_pool_kinds_in_rows(memory_accounting.get("endpoints"))
    _correct_pool_kinds_in_rows(memory_accounting.get("excluded"))
    rpc_by_norm: dict[str, dict] = {}
    for row in rpc:
        key = _normalized_endpoint(str(row.get("endpoint") or ""))
        if key and key not in rpc_by_norm:
            rpc_by_norm[key] = row
    for endpoint_row in memory_accounting.get("endpoints") or []:
        if not isinstance(endpoint_row, dict):
            continue
        source_row = rpc_by_norm.get(_normalized_endpoint(str(endpoint_row.get("endpoint") or "")))
        if not source_row:
            continue
        for key in (
            "observation_source",
            "provenance",
            "observed_at",
            "memory_source",
            "memory_cap",
            "memory_observed_at",
            "memory_fresh",
        ):
            if source_row.get(key) is not None and key not in endpoint_row:
                endpoint_row[key] = source_row[key]

    with _lock:
        job = dict(_job)
        if schedule_plan is not None:
            _cache["schedule_plan"] = schedule_plan
    adaptive_state = adaptive_scheduler_state(schedule_mode, llama)

    if rpc_probe_observed_at:
        memory_observed_at = _iso_timestamp(rpc_probe_observed_at)
    elif rpc_observed_iso:
        memory_observed_at = rpc_observed_iso
    elif active_ctx.get("active") and placement_observed_iso:
        memory_observed_at = placement_observed_iso
    elif rpc_cache_at:
        memory_observed_at = _iso_timestamp(rpc_cache_at)
    else:
        memory_observed_at = None
    shared_freshness = {
        "placement_observed_at": placement_observed_iso if active_ctx.get("active") else None,
        "rpc_observed_at": rpc_observed_iso,
        "telemetry_observed_at": telemetry_observed_iso,
        "memory_observed_at": memory_observed_at,
    }
    device_state_projection = {
        "placement": {
            "active": bool(active_ctx.get("active")),
            "verification": active_ctx.get("verification"),
            "source": active_ctx.get("source"),
            "observed_at": placement_observed_iso if active_ctx.get("active") else None,
            "active_endpoints": list(active_ctx.get("endpoints") or []) if active_ctx.get("active") else [],
        },
        "rpc": {
            "observed_at": rpc_observed_iso,
            "provenance": (
                "rpc_probe"
                if fresh_probe_rows
                else "verified_placement"
                if active_ctx.get("active")
                else None
            ),
            "device_count": len(rpc),
            "selected_device_count": sum(1 for row in rpc if row.get("selected")),
        },
        "telemetry": {
            "observed_at": telemetry_observed_iso,
        },
        "placement_observed_at": placement_observed_iso if active_ctx.get("active") else None,
        "rpc_observed_at": rpc_observed_iso,
        "telemetry_observed_at": telemetry_observed_iso,
        "active_members": list(active_ctx.get("endpoints") or []) if active_ctx.get("active") else [],
        "freshness": dict(shared_freshness),
        "machines": [
            {"name": item.get("name"), **(item.get("device_state") or {})}
            for item in machines
        ],
        "devices": [
            {
                "endpoint": row.get("endpoint"),
                "id": row.get("id"),
                "device_key": row.get("device_key") or row.get("backend_id"),
                "kind": row.get("kind"),
                "total_mib": row.get("total_mib"),
                "free_mib": row.get("free_mib"),
                "selected": bool(row.get("selected")),
                "active_placement": bool(row.get("active_placement")),
                "serving": bool(row.get("serving")),
                "standby": bool(row.get("standby")),
                "not_selected": bool(row.get("not_selected")),
                "selection_state": row.get("selection_state"),
                "planned_layers": row.get("planned_layers"),
                "layers": row.get("layers"),
                "actual_layers": row.get("actual_layers"),
                "layer_range": row.get("layer_range"),
                "exclusion_code": row.get("exclusion_code"),
                "exclusion_reason": row.get("exclusion_reason"),
                "observation_source": row.get("observation_source"),
                "provenance": row.get("provenance"),
                "observed_at": row.get("observed_at"),
                "memory_source": row.get("memory_source"),
            }
            for row in rpc
        ],
    }
    result = {
        "updated": time.strftime("%H:%M:%S"),
        "memory_observed_at": memory_observed_at,
        "device_state": device_state_projection,
        "machines": machines,
        "online": sum(1 for m in machines if m["online"]),
        "total_machines": len(machines),
        "ram_total": sum(m["ram_total"] for m in known) + discrete_total,
        "ram_free": sum(m["ram_free"] or 0 for m in known) + discrete_free,
        "gpu_total": gpu_total,
        "gpu_free": gpu_free,
        "workers_up": sum(1 for m in machines if m.get("worker") == "up"),
        **memory,
        "memory_accounting": memory_accounting,
        "coordinator_memory": coordinator_memory,
        "host_memory": host_memory_caps,
        "online_worker_endpoints": sorted(online_endpoints),
        "phone_hosts": sorted(phone_hosts),
        "schedule_mode": schedule_mode,
        "schedule_model": schedule_model,
        "schedule_ctx": schedule_ctx,
        "launch_profile": LAUNCH_PROFILE_NAME,
        **adaptive_state,
        "auto_distribute": auto_distribute,
        "excluded_devices": excluded_devices,
        "schedule_plan": schedule_plan,
        "placement_preview": placement_preview,
        "mobile_policy": mobile_policy.policy_metadata(),
        "mobile_runtime_monitor": mobile_runtime.runtime_snapshot(),
        "mobile_worker_profiles": {
            **mobile_worker_profiles.profiles_api_payload(),
            "overhead_margin_mib": mobile_rpc_policy.mobile_overhead_margin_mib(),
        },
        "rpc": rpc,
        "mdns_services": mdns_rows,
        "workers_status": workers_status,
        "worker_ladder": worker_states.snapshot(),
        "inference_members": worker_states.inference_membership(),
        "worker_ladder_states": list(worker_states.LADDER) + [worker_states.QUARANTINED],
        "ollama": ollama,
        "ollama_bind": listen_addresses(11434),
        "llama": llama,
        "gguf_models": _enriched_gguf_models(),
        "cluster_models": [
            {
                "name": "stories15M Q4_0",
                "where": f"{SERVER_NAME}:{MODEL_PATH}" if SERVER_NAME and MODEL_PATH else MODEL_PATH,
                "note": "Tiny cluster test model, not served by Ollama.",
            }
        ],
        "job": job,
        "layer_note": layer_note(machines, mode=schedule_mode),
        "scan_message": scan_message_text,
        "error": None if srv.get("ok") or srv.get("total") or server_rpc else srv.get("error"),
    }
    result["operations"] = dashboard_presentation.build_operations(result)
    return result

def _past_deadline(deadline: float) -> None:
    if time.monotonic() > deadline:
        raise TimeoutError("Extraction took too long.")


def docx_text(data: bytes, deadline: float | None = None) -> str:
    if len(data) > MAX_ATTACHMENT_BYTES:
        raise ValueError("Attachment is too large.")
    limit = time.monotonic() + MAX_EXTRACT_SECONDS if deadline is None else deadline
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        infos = archive.infolist()
        if len(infos) > 64:
            raise ValueError("Attachment has too many entries.")
        declared = sum(info.file_size for info in infos)
        if declared > MAX_DECOMPRESSED_BYTES:
            raise ValueError("Attachment expands too far.")
        _past_deadline(limit)
        xml = archive.read("word/document.xml")
        if len(xml) > MAX_DECOMPRESSED_BYTES:
            raise ValueError("Attachment expands too far.")
    root = ElementTree.fromstring(xml)
    paragraphs = []
    for paragraph in root.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p"):
        _past_deadline(limit)
        words = [
            node.text or ""
            for node in paragraph.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t")
        ]
        line = "".join(words).strip()
        if line:
            paragraphs.append(line)
    return "\n".join(paragraphs)[:100000]


def clean_extracted(text: str) -> str:
    text = text.replace("\x00", "").replace("\r", "\n")
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def pdf_text(data: bytes, deadline: float | None = None) -> str:
    """Read the PDF text layer. Scans without embedded text stay empty."""
    try:
        import PyPDF2
    except ImportError:
        PyPDF2 = None
    pages: list[str] = []
    limit = time.monotonic() + MAX_EXTRACT_SECONDS if deadline is None else deadline
    if len(data) > MAX_ATTACHMENT_BYTES:
        raise ValueError("Attachment is too large.")
    if PyPDF2 is not None:
        try:
            reader = PyPDF2.PdfReader(io.BytesIO(data))
        except Exception:  # noqa: BLE001
            reader = None
        if reader is not None:
            for index, page in enumerate(reader.pages, start=1):
                _past_deadline(limit)
                if index > 200:
                    break
                try:
                    page_text = clean_extracted(page.extract_text() or "")
                except Exception:  # noqa: BLE001
                    page_text = ""
                if page_text:
                    pages.append(f"--- page {index} ---\n{page_text}")
    text = "\n\n".join(pages)
    if readable_text(text):
        return text[:100000]
    return text[:100000]


def readable_text(text: str) -> bool:
    sample = text[:4000]
    if len(sample.strip()) < 8:
        return False
    good = sum(ch.isalnum() or ch.isspace() or ch in ".,;:!?-—\"'«»()/%" for ch in sample)
    return good / len(sample) > 0.85


def extract_attachment(name: str, data: bytes) -> str:
    if len(data) > MAX_ATTACHMENT_BYTES:
        raise ValueError("Attachment is too large.")
    deadline = time.monotonic() + MAX_EXTRACT_SECONDS
    lower = name.lower()
    if lower.endswith(".docx"):
        text = docx_text(data, deadline)
    elif lower.endswith(".pdf"):
        text = pdf_text(data, deadline)
    else:
        _past_deadline(deadline)
        text = data.decode("utf-8", errors="replace")[:100000]
    if not readable_text(text):
        raise ValueError(
            "No readable text in that file. A scanned PDF needs its pages attached as images."
        )
    return text


def _load_progress_state(state: Mapping | None = None) -> dict:
    """Return the canonical JSON-safe load progress snapshot without sampling."""
    if isinstance(state, Mapping):
        existing = state.get("load_progress")
        if isinstance(existing, Mapping):
            return copy.deepcopy(dict(existing))
    try:
        snapshot = distributed.load_progress_snapshot()
    except Exception:  # noqa: BLE001 - telemetry read must never break state
        snapshot = None
    if isinstance(snapshot, Mapping):
        try:
            progress = copy.deepcopy(dict(snapshot))
        except Exception:  # noqa: BLE001
            progress = dict(snapshot)
    else:
        progress = {}
    # If no load monitor is active (for example a mocked server state in a
    # control-plane test), project the observed job stage without sampling.
    if (
        progress
        and not progress.get("active")
        and progress.get("status") == "idle"
        and isinstance(state, Mapping)
    ):
        job = state.get("job")
        if isinstance(job, Mapping) and job.get("running") is True:
            progress["active"] = True
            progress["status"] = "running"
            progress["deployment_id"] = (
                job.get("request_id") or progress.get("deployment_id")
            )
            progress["request_id"] = job.get("request_id") or progress.get("request_id")
            progress["model"] = job.get("model") or progress.get("model")
            stage = load_lifecycle.normalize_stage(job.get("stage")) or job.get("stage")
            progress["stage"] = stage
            progress["phase"] = progress.get("phase") or stage
            fraction = (
                load_lifecycle.stage_progress(stage) if stage else None
            )
            if fraction is not None:
                progress["progress"] = round(float(fraction), 4)
                progress["progress_pct"] = round(float(fraction) * 100.0, 1)
                progress["progress_percent"] = progress["progress_pct"]
                progress["progress_source"] = "stage_estimate"
            quality = progress.get("diagnostics_quality")
            if isinstance(quality, Mapping):
                quality = dict(quality)
                quality["progress_source"] = progress.get("progress_source")
                progress["diagnostics_quality"] = quality
    return progress


def _attach_load_progress_to_state(state: Mapping | None) -> dict:
    result = dict(state) if isinstance(state, Mapping) else {}
    progress = _load_progress_state(result)
    result["load_progress"] = progress
    job = result.get("job")
    if isinstance(job, Mapping):
        job_copy = dict(job)
        job_copy["load_progress"] = copy.deepcopy(progress)
        result["job"] = job_copy
    llama = result.get("llama")
    if isinstance(llama, Mapping):
        llama_copy = dict(llama)
        llama_copy.setdefault("load_progress", copy.deepcopy(progress))
        result["llama"] = llama_copy
    return result


def _load_progress_worker_telemetry(endpoint: str) -> dict | None:
    """Return cached observed worker telemetry for a RPC endpoint (read-only)."""
    normalized = _normalized_endpoint(str(endpoint or ""))
    if not normalized:
        return None
    parsed = endpoint_host_port(normalized)
    host = (parsed[0] if parsed else "").strip("[]").lower()
    with _lock:
        cached = _cache.get("state")
    if not isinstance(cached, Mapping):
        return None
    merged: dict = {}
    matched = False

    def consider(row: Mapping) -> None:
        nonlocal matched
        if not isinstance(row, Mapping):
            return
        row_endpoint = str(row.get("endpoint") or "").strip()
        if row_endpoint and _normalized_endpoint(row_endpoint) == normalized:
            matched = True
        elif not row_endpoint and host:
            row_host = str(row.get("ip") or row.get("host") or "").strip().strip("[]").lower()
            if row_host and row_host == host:
                matched = True
            else:
                return
        else:
            return
        for key, value in row.items():
            if value is not None:
                merged[key] = value
        contract = row.get("memory_contract")
        if isinstance(contract, Mapping):
            existing = merged.get("memory_contract")
            combined = dict(existing) if isinstance(existing, Mapping) else {}
            combined.update(dict(contract))
            merged["memory_contract"] = combined

    for key in ("rpc", "workers_status", "worker_ladder"):
        rows = cached.get(key)
        if isinstance(rows, list):
            for row in rows:
                consider(row)
    for machine in cached.get("machines") or []:
        if not isinstance(machine, Mapping):
            continue
        consider(machine)
        for key in ("devices", "layer_parts"):
            for row in machine.get(key) or []:
                if isinstance(row, Mapping):
                    consider(row)
    machine_rows = cached.get("machines") or []
    for machine in machine_rows:
        if not isinstance(machine, Mapping):
            continue
        machine_endpoint = _normalized_endpoint(str(machine.get("endpoint") or ""))
        if machine_endpoint == normalized:
            consider(machine)
    if not matched:
        return None
    merged.setdefault("endpoint", normalized)
    return merged


def _refresh_job_load_progress() -> None:
    try:
        progress = distributed.load_progress_snapshot()
    except Exception:  # noqa: BLE001
        progress = None
    if isinstance(progress, Mapping):
        with _lock:
            if isinstance(_job, dict):
                _job["load_progress"] = copy.deepcopy(dict(progress))


def _state_snapshot(state: dict, captured_at: float | None = None) -> dict:
    """Return a state copy annotated with cache freshness metadata.

    The dashboard may serve the last complete snapshot while a background
    refresh is running.  Keep that compatibility behaviour, while making the
    age and refresh outcome explicit to API consumers and benchmark gates.
    """
    now = time.time()
    captured = float(captured_at or _cache.get("state_at") or now)
    age_ms = max(0.0, (now - captured) * 1000.0)
    refreshing = bool(_state_refreshing)
    error = _cache.get("state_refresh_error")
    stale = age_ms > STATE_CACHE_TTL * 1000.0 or bool(error)
    result = dict(state)
    result.update(
        {
            "snapshot_timestamp": datetime.fromtimestamp(
                captured, tz=timezone.utc
            ).isoformat().replace("+00:00", "Z"),
            "snapshot_age_ms": round(age_ms, 1),
            "refresh_in_progress": refreshing,
            "last_refresh_error": str(error) if error else None,
            "telemetry_stale": stale,
        }
    )
    result["telemetry"] = {
        "snapshot_timestamp": result["snapshot_timestamp"],
        "snapshot_age_ms": result["snapshot_age_ms"],
        "refresh_in_progress": refreshing,
        "last_refresh_error": result["last_refresh_error"],
        "stale": stale,
    }
    result = _attach_load_progress_to_state(result)
    try:
        result["lifecycle"] = load_lifecycle.infer_progress(
            result.get("job") if isinstance(result.get("job"), dict) else None,
            result.get("llama") if isinstance(result.get("llama"), dict) else None,
            result,
        )
    except Exception:  # noqa: BLE001
        pass
    return result


def _snapshot_placement_context_endpoints(llama: Mapping | None) -> set[str]:
    if not isinstance(llama, Mapping):
        return set()
    placement = llama.get("placement")
    if not isinstance(placement, Mapping):
        return set()
    rows = placement.get("predicted_devices") or placement.get("devices") or []
    endpoints: set[str] = set()
    for row in rows:
        if isinstance(row, Mapping) and row.get("endpoint"):
            endpoints.add(_normalized_endpoint(str(row.get("endpoint"))))
    return endpoints


def _machine_matches_endpoints(item: Mapping, endpoints: set[str]) -> bool:
    if not endpoints:
        return False
    name = str(item.get("name") or "")
    ip = str(item.get("ip") or item.get("host") or "").strip().lower()
    for endpoint in endpoints:
        if LAYER_ENDPOINTS.get(name) and _normalized_endpoint(LAYER_ENDPOINTS.get(name) or "") == endpoint:
            return True
        parsed = endpoint_host_port(endpoint)
        host = parsed[0].strip("[]").lower() if parsed else endpoint.split(":", 1)[0]
        if host and host == ip:
            return True
        if PC_NAME and name == PC_NAME and PC_ENDPOINT and _normalized_endpoint(PC_ENDPOINT) == endpoint:
            return True
        if SERVER_NAME and name == SERVER_NAME and SERVER_ENDPOINT and _normalized_endpoint(SERVER_ENDPOINT) == endpoint:
            return True
    return False


def _reconcile_cached_snapshot_with_live_llama(
    snapshot: Mapping, llama: Mapping
) -> dict:
    """Keep cached machine/worker rows consistent with the live coordinator.

    The state cache intentionally serves the last complete snapshot while a
    background refresh runs.  Control-plane fields (llama/job) are always live;
    this helper also clears stale active-placement projections from the cached
    rows when the live coordinator is not serving that placement, so
    ``/api/state``, workers, machines and UI never report old inference as
    active after a failed/cancelled unload or replacement load.
    """
    state = copy.deepcopy(dict(snapshot)) if isinstance(snapshot, Mapping) else {}
    state["llama"] = dict(llama)
    live_ctx = _verified_placement_context(dict(llama))
    devices_state = state.get("device_state") if isinstance(state.get("device_state"), dict) else None
    placement_block = (
        devices_state.get("placement")
        if isinstance(devices_state, Mapping)
        and isinstance(devices_state.get("placement"), Mapping)
        else {}
    )
    machines = state.get("machines") if isinstance(state.get("machines"), list) else []
    workers = state.get("workers_status") if isinstance(state.get("workers_status"), list) else []
    ladder = state.get("worker_ladder") if isinstance(state.get("worker_ladder"), list) else []
    cached_llama = snapshot.get("llama") if isinstance(snapshot, Mapping) else None
    had_active = bool(
        placement_block.get("active")
        or (devices_state or {}).get("active_members")
        or state.get("inference_members")
        or any(
            isinstance(m, Mapping)
            and (
                m.get("active_member")
                or m.get("serving")
                or (isinstance(m.get("device_state"), Mapping) and m["device_state"].get("active_member"))
            )
            for m in machines
        )
        or any(
            isinstance(row, Mapping)
            and (row.get("active_member") or row.get("active_placement") or row.get("serving"))
            for row in workers + ladder
        )
    )
    live_eps = set(live_ctx.get("endpoints") or []) if live_ctx.get("active") else set()
    identity_changed = False
    if not live_ctx.get("active"):
        if not had_active:
            return state
        try:
            for existing in worker_states.snapshot():
                ep = str(existing.get("endpoint") or "")
                if worker_states.is_explicitly_qualified(existing):
                    continue
                if ep and (
                    existing.get("inference_member")
                    or existing.get("serving")
                    or existing.get("state") == worker_states.ACTIVE_WORKER
                ):
                    worker_states.standby(
                        ep,
                        name=existing.get("name"),
                        detail="standby: no active verified placement",
                    )
        except (ValueError, RuntimeError):
            pass
        state["inference_members"] = worker_states.inference_membership()
        state["worker_ladder"] = worker_states.snapshot()
    else:
        cached_eps = _snapshot_placement_context_endpoints(cached_llama)
        cached_identity = (
            (cached_llama or {}).get("model"),
            (cached_llama or {}).get("deployment_id"),
            (cached_llama or {}).get("pid"),
        )
        live_identity = (
            llama.get("model"),
            llama.get("deployment_id"),
            llama.get("pid"),
        )
        identity_changed = bool(
            had_active and (cached_eps != live_eps or cached_identity != live_identity)
        )
        if had_active and cached_eps == live_eps and cached_identity == live_identity:
            return state

    if not (had_active or devices_state is not None or machines):
        return state

    observed_at = live_ctx.get("observed_at")
    for item in machines:
        if not isinstance(item, dict):
            continue
        matches = bool(live_eps) and _machine_matches_endpoints(item, live_eps)
        if matches and item.get("layer_actual") is not None:
            # The live deployment identity differs from the cached one; old
            # measured shares belong to the previous process/model.
            item["layer_actual"] = None
            item["layer_actual_parts"] = []
        if not matches:
            item["active_member"] = False
            item["serving"] = False
            if item.get("inference_member"):
                item["inference_member"] = False
            if item.get("layer_actual") is not None:
                item["layer_actual"] = None
                item["layer_actual_parts"] = []
            ds = item.get("device_state") if isinstance(item.get("device_state"), dict) else None
            if ds is not None:
                was_serving = ds.get("state") == "serving"
                ds["active_member"] = False
                ds["inference_member"] = False
                ds["serving"] = False
                if was_serving:
                    if ds.get("offline") or not item.get("online"):
                        ds["state"] = "offline"
                    elif ds.get("candidate") or item.get("mobile"):
                        ds["state"] = "candidate"
                    elif item.get("worker") == "up":
                        ds["state"] = "standby"
                ds["placement_observed_at"] = None
                ds["active_member"] = False
                freshness = ds.get("freshness") if isinstance(ds.get("freshness"), dict) else None
                if freshness is not None:
                    freshness["active_member"] = False
                    freshness["placement_observed_at"] = None
                    if not matches:
                        freshness["serving"] = False
        else:
            item["online"] = True
            item["worker"] = "up"
            item["active_member"] = True
            item["inference_member"] = True
            item["serving"] = True
            ds = item.get("device_state") if isinstance(item.get("device_state"), dict) else None
            if ds is not None:
                ds["state"] = "serving"
                ds["active_member"] = True
                ds["inference_member"] = True
                ds["serving"] = True
                ds["placement_observed_at"] = observed_at
                freshness = ds.get("freshness") if isinstance(ds.get("freshness"), dict) else None
                if freshness is not None:
                    freshness["active_member"] = True
                    freshness["serving"] = True
                    freshness["placement_observed_at"] = observed_at

    live_active = bool(live_ctx.get("active"))
    live_selected_rows = _active_selected_device_rows(live_ctx)
    live_total_layers = sum(
        int(row.get("layers") or row.get("planned_layers") or 0)
        for row in live_selected_rows
    )

    def reconcile_inventory_rows(rows: list) -> bool:
        cleared_any = False
        for row in rows:
            if not isinstance(row, dict):
                continue
            had_marker = bool(
                row.get("active_placement")
                or row.get("selected")
                or row.get("serving")
                or row.get("selection_state") in {"selected", "not_selected"}
            )
            match = None
            if live_active:
                for candidate in live_selected_rows:
                    if _device_rows_match(row, candidate):
                        match = candidate
                        break
            _annotate_device_selection_flags(
                [row],
                selected_rows=live_selected_rows,
                active=live_active,
            )
            if live_active:
                if match is not None:
                    planned = match.get("planned_layers", match.get("layers"))
                    if planned is not None:
                        row["planned_layers"] = planned
                    if match.get("layers") is not None:
                        row["layers"] = match.get("layers")
                    if match.get("layer_range") is not None:
                        row["layer_range"] = match.get("layer_range")
                    if match.get("share") is not None:
                        row["share"] = match.get("share")
                    elif row.get("layers") is not None and live_total_layers:
                        try:
                            row["share"] = float(row["layers"]) / float(live_total_layers)
                        except (TypeError, ValueError):
                            pass
                row["actual_layers"] = None
            elif had_marker:
                row["planned_layers"] = 0
                row["layers"] = 0
                row["actual_layers"] = None
                row["layer_range"] = None
                row["exclusion_code"] = ""
                row["exclusion_reason"] = ""
                row["excluded"] = False
                if "share" in row:
                    row["share"] = 0.0
                cleared_any = True
        return cleared_any

    state_rpc = state.get("rpc") if isinstance(state.get("rpc"), list) else []
    reconcile_inventory_rows(state_rpc)
    for item in machines:
        if not isinstance(item, dict):
            continue
        devices = item.get("devices") if isinstance(item.get("devices"), list) else []
        reconcile_inventory_rows(devices)
        parts = item.get("layer_parts") if isinstance(item.get("layer_parts"), list) else []
        cleared_parts = reconcile_inventory_rows(parts)
        if live_active:
            item["planned_layers"] = sum(
                int((part or {}).get("planned_layers") or (part or {}).get("layers") or 0)
                for part in parts
                if isinstance(part, Mapping)
            )
            predicted_share = sum(
                float((part or {}).get("share") or 0.0)
                for part in parts
                if isinstance(part, Mapping)
            )
            if parts:
                item["layer_share"] = predicted_share
                item["layer_predicted"] = predicted_share
            item["actual_layers"] = None
            item["layer_actual"] = None
            item["layer_actual_parts"] = []
        elif cleared_parts:
            item["layer_share"] = None
            item["layer_predicted"] = None
            item["planned_layers"] = 0
            item["actual_layers"] = None
            item["memory_used_mib"] = None
            item["memory_available_mib"] = None
        ds = item.get("device_state") if isinstance(item.get("device_state"), dict) else None
        if ds is not None and isinstance(item.get("devices"), list):
            ds["devices"] = _device_state_inventory(item)
            ds["planned_layers"] = item.get("planned_layers")
            ds["actual_layers"] = item.get("actual_layers")

    for row in workers:
        if not isinstance(row, dict):
            continue
        endpoint = _normalized_endpoint(str(row.get("endpoint") or ""))
        active_row = bool(live_eps and endpoint in live_eps)
        row["active_placement"] = active_row
        row["active_member"] = active_row
        if active_row:
            row["inference_member"] = True
            row["serving"] = True
        else:
            if row.get("inference_member") or row.get("serving"):
                row["inference_member"] = False
                row["serving"] = False

    if isinstance(devices_state, dict):
        devices_state["placement"] = {
            "active": bool(live_ctx.get("active")),
            "verification": live_ctx.get("verification") or "unavailable",
            "source": live_ctx.get("source") if live_ctx.get("active") else None,
            "observed_at": observed_at if live_ctx.get("active") else None,
            "active_endpoints": sorted(live_eps) if live_ctx.get("active") else [],
            "deployment_id": llama.get("deployment_id"),
        }
        devices_state["placement_observed_at"] = observed_at if live_ctx.get("active") else None
        devices_state["active_members"] = sorted(live_eps) if live_ctx.get("active") else []
        freshness = devices_state.get("freshness") if isinstance(devices_state.get("freshness"), dict) else None
        if freshness is not None:
            freshness["placement_observed_at"] = observed_at if live_ctx.get("active") else None
        devices_state["machines"] = [
            {"name": item.get("name"), **(item.get("device_state") or {})}
            for item in machines
            if isinstance(item, dict)
        ]
        if isinstance(state.get("rpc"), list):
            devices_state["devices"] = [
                {
                    "endpoint": row.get("endpoint"),
                    "id": row.get("id"),
                    "device_key": row.get("device_key") or row.get("backend_id"),
                    "kind": row.get("kind"),
                    "total_mib": row.get("total_mib"),
                    "free_mib": row.get("free_mib"),
                    "selected": bool(row.get("selected")),
                    "active_placement": bool(row.get("active_placement")),
                    "serving": bool(row.get("serving")),
                    "standby": bool(row.get("standby")),
                    "not_selected": bool(row.get("not_selected")),
                    "selection_state": row.get("selection_state"),
                    "planned_layers": row.get("planned_layers"),
                    "layers": row.get("layers"),
                    "actual_layers": row.get("actual_layers"),
                    "layer_range": row.get("layer_range"),
                    "exclusion_code": row.get("exclusion_code"),
                    "exclusion_reason": row.get("exclusion_reason"),
                    "observation_source": row.get("observation_source"),
                    "provenance": row.get("provenance"),
                    "observed_at": row.get("observed_at"),
                    "memory_source": row.get("memory_source"),
                }
                for row in state.get("rpc")
                if isinstance(row, Mapping)
            ]
    if isinstance(snapshot, Mapping) and isinstance(snapshot.get("device_state"), Mapping):
        state["device_state"] = devices_state
    return state


def current_state() -> dict:
    """Return a cached snapshot and refresh it asynchronously when stale.

    State collection performs network and process probes. Keeping that work out
    of the request thread prevents overlapping browser polls from turning a
    slow worker probe into a slow dashboard. The first request still builds a
    snapshot synchronously so the API has useful data immediately after start.
    """
    def with_live_control_plane(snapshot: dict) -> dict:
        # Worker discovery may be slow, but coordinator/job state must remain
        # fresh for deploy controls and qualification harnesses. Also clear
        # stale active-placement projections from the cached machines/workers
        # when the live coordinator no longer serves them.
        live_llama = llama_status()
        reconciled = _reconcile_cached_snapshot_with_live_llama(
            snapshot, live_llama
        )
        reconciled["llama"] = live_llama
        with _lock:
            reconciled["job"] = dict(_job)
        return reconciled

    # Never let a dashboard poll join the same synchronous RPC/load path as a
    # mutating job. The operator needs a responsive status endpoint precisely
    # while a model is loading or being unloaded; the next poll after the job
    # completes invalidates and rebuilds the live snapshot.
    if not _lock.acquire(timeout=0.05):
        # A coordinator post-load diagnostic must never make the status API
        # wait behind the model lock. Return the last complete snapshot and
        # let the next poll observe the finalized control-plane state.
        snapshot = dict(_cache.get("state") or {"machines": []})
        snapshot["job"] = dict(_job)
        return _state_snapshot(snapshot)
    try:
        job_running = bool(_job.get("running"))
        job_snapshot = dict(_job)
        cached_during_job = _cache.get("state")
    finally:
        _lock.release()
    if job_running:
        snapshot = dict(cached_during_job or {"machines": []})
        # A load can finish in llama-server before the worker thread has
        # completed its diagnostic bookkeeping. Probe health and /v1/models
        # directly here; llama_status() also reads coordinator state and can
        # contend with the load thread while it is finalizing diagnostics.
        reconciled = False
        reconciled_request_id = None
        reconciled_message = None
        with _lock:
            if (
                _job.get("running")
                and _job.get("action") == "llama_load"
                and _healthy_model_matches_job(str(_job.get("model") or ""))
            ):
                label = _job.get("model")
                now = time.time()
                reconciled_message = f"{label} is ready at {llama_base_url()}."
                _job.update(
                    running=False,
                    ok=True,
                    message=reconciled_message,
                    stage=load_lifecycle.STAGE_READY,
                    finished_at=now,
                    updated_at=now,
                )
                reconciled_request_id = _job.get("request_id")
                reconciled = True
            snapshot["job"] = dict(_job)
        if reconciled:
            live = dict(snapshot.get("llama") or {})
            live.update(
                running=True,
                ready=True,
                healthy=True,
                model=job_snapshot.get("model"),
                state_source="live_process",
            )
            snapshot["llama"] = live
            _history_update(
                reconciled_request_id,
                stage=load_lifecycle.STAGE_READY,
                status="completed",
                message=reconciled_message,
            )
            _history_finish(
                reconciled_request_id,
                "completed",
                message=reconciled_message,
            )
        return _state_snapshot(snapshot)

    cached = _cache.get("state")
    age = time.time() - float(_cache.get("state_at") or 0.0)
    if cached and age < STATE_CACHE_TTL:
        snapshot = dict(cached)
        with _lock:
            snapshot["job"] = dict(_job)
        # The coordinator can finish loading/unloading between slow worker
        # inventory refreshes. Always expose the live control plane even when
        # the cached machine snapshot itself is recent.
        return _state_snapshot(with_live_control_plane(snapshot))
    if cached:
        # A post-load invalidation starts a potentially slow full worker
        # refresh. Keep the API responsive with the last complete snapshot
        # until that background refresh has published its replacement.
        if _state_refreshing:
            started_at = float(_cache.get("state_refresh_started_at") or 0.0)
            if not started_at or time.time() - started_at >= STATE_REFRESH_TIMEOUT:
                # The previous refresh exceeded its budget (an abandoned
                # probe thread may still be blocked in the OS). Start a fresh
                # generation so the dashboard recovers instead of serving a
                # stale snapshot forever.
                _schedule_state_refresh()
            snapshot = dict(cached)
            with _lock:
                snapshot["job"] = dict(_job)
            return _state_snapshot(with_live_control_plane(snapshot))
        _schedule_state_refresh()
        snapshot = dict(cached)
        with _lock:
            snapshot["job"] = dict(_job)
        return _state_snapshot(with_live_control_plane(snapshot))
    with _state_lock:
        cached = _cache.get("state")
        if cached:
            _schedule_state_refresh()
            return _state_snapshot(with_live_control_plane(cached))
        # Keep the first health/UI request bounded after a service restart.
        # The core profile is enough to expose coordinator status while the
        # broader LAN inventory refreshes in the background.
        state = build_state(refresh_scope="core")
        _cache["state"] = state
        _cache["state_at"] = time.time()
        _cache["state_refresh_error"] = None
        _schedule_state_refresh()
        return _state_snapshot(state)


def _schedule_state_refresh() -> None:
    global _state_refreshing, _state_refresh_generation
    with _state_refresh_lock:
        now = time.time()
        if _state_refreshing:
            started_at = float(_cache.get("state_refresh_started_at") or 0.0)
            if started_at and now - started_at < STATE_REFRESH_TIMEOUT:
                return
            _cache["state_refresh_error"] = (
                "State refresh exceeded its time budget; retrying with a fresh worker probe."
            )
        _state_refresh_generation += 1
        generation = _state_refresh_generation
        _state_refreshing = True
        _cache["state_refresh_started_at"] = now
    thread = threading.Thread(
        target=_refresh_state_background,
        args=(generation,),
        name="state-refresh",
        daemon=True,
    )
    thread.start()


def _healthy_model_matches_job(requested: str) -> bool:
    """Return true only when the healthy coordinator serves ``requested``.

    This intentionally avoids the dashboard coordinator lock.  The load
    worker may still be finalizing its diagnostic snapshot while llama-server
    is already accepting requests.
    """
    if not requested or not llama_server_healthy():
        return False
    try:
        with urllib.request.urlopen(f"{llama_base_url()}/v1/models", timeout=2) as response:
            payload = json.loads(response.read().decode(errors="replace"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError):
        return False
    rows = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return False
    requested_norm = requested.strip().lower()
    candidates: set[str] = set()
    for row in rows:
        if isinstance(row, dict):
            for key in ("id", "name", "model"):
                value = str(row.get(key) or "").strip().lower()
                if value:
                    candidates.add(value)
    candidates.discard("")
    if requested_norm in candidates:
        return True
    requested_name = Path(requested_norm).name
    names = {Path(value).name for value in candidates}
    stems = {Path(value).stem for value in names}
    return requested_name in names or requested_name in stems


def _refresh_state_background(generation: int | None = None) -> None:
    global _state_refreshing, _state_refresh_generation
    if generation is None:
        with _state_refresh_lock:
            generation = _state_refresh_generation
    try:
        # Build outside _state_lock so a timed-out generation cannot block a
        # replacement generation forever. Publication is still serialized and
        # guarded by the generation token.
        state = build_state()
        with _state_lock:
            if generation != _state_refresh_generation:
                return
            _cache["state"] = state
            _cache["state_at"] = time.time()
            _cache["state_refresh_error"] = None
    except Exception as exc:  # noqa: BLE001 - preserve the last complete snapshot
        with _state_refresh_lock:
            if generation == _state_refresh_generation:
                _cache["state_refresh_error"] = f"{type(exc).__name__}: {exc}"
    finally:
        with _state_refresh_lock:
            if generation == _state_refresh_generation:
                _state_refreshing = False


def ollama_bind(environ: dict | None = None) -> str:
    """Loopback unless a single interface is named and remote access is explicit.

    OLLAMA_BIND=192.168.250.20:11434 and OLLAMA_ALLOW_REMOTE=1 listens on that
    address. 0.0.0.0 and :: are refused. The default is 127.0.0.1:11434,
    which is also Ollama's own default.
    """
    source = os.environ if environ is None else environ
    raw = (source.get("OLLAMA_BIND") or "127.0.0.1:11434").strip() or "127.0.0.1:11434"
    host, sep, port = raw.rpartition(":")
    if not sep or not host or not port.isdigit():
        raise RuntimeError("OLLAMA_BIND must look like 127.0.0.1:11434.")
    if host in {"0.0.0.0", "::"}:
        raise RuntimeError(
            "Refusing to bind Ollama on every interface. Set OLLAMA_BIND to one address."
        )
    if host not in _LOOPBACK_HOSTS and source.get("OLLAMA_ALLOW_REMOTE") != "1":
        raise RuntimeError(
            "Ollama stays on loopback unless OLLAMA_BIND names one interface "
            "and OLLAMA_ALLOW_REMOTE=1."
        )
    return f"{host}:{port}"


def start_ollama() -> str:
    bind = ollama_bind()
    host, _, port_text = bind.rpartition(":")
    port = int(port_text)
    if port_open("127.0.0.1", port, timeout=0.6) or (
        host not in _LOOPBACK_HOSTS and port_open(host, port, timeout=0.6)
    ):
        return f"Ollama is already running on port {port}."
    if not OLLAMA.exists():
        raise FileNotFoundError(f"Ollama was not found at {OLLAMA}")
    env = os.environ.copy()
    env["OLLAMA_HOST"] = bind
    subprocess.Popen(
        [str(OLLAMA), "serve"],
        env=env,
        cwd=str(OLLAMA.parent),
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    probe = "127.0.0.1" if host in _LOOPBACK_HOSTS else host
    for _ in range(20):
        if port_open(probe, port, timeout=0.4):
            return f"Ollama is up on {bind}."
        time.sleep(0.4)
    return f"Ollama was started, but {bind} is not open yet."


def load_model(name: str) -> str:
    if not name:
        raise ValueError("Choose a model first.")
    code, body = ollama_api(
        "/api/generate",
        {"model": name, "prompt": "hi", "stream": False, "keep_alive": "30m", "options": {"num_predict": 1}},
        timeout=600,
    )
    if code != 200:
        detail = body.get("error") if isinstance(body, dict) else body
        raise RuntimeError(detail or f"Ollama returned {code}")
    return f"{name} is loaded."


class JobCancelled(RuntimeError):
    pass


def _update_job_stage(stage: str | None, message: str | None = None) -> None:
    now = time.time()
    with _lock:
        if stage is not None:
            _job["stage"] = stage
        if message is not None:
            _job["message"] = message
        _job["updated_at"] = now
        request_id = _job.get("request_id")
    if request_id and stage:
        status = {
            load_lifecycle.STAGE_READY: "completed",
            load_lifecycle.STAGE_FAILED: "failed",
            load_lifecycle.STAGE_CANCELLED: "cancelled",
        }.get(stage, "running")
        fields: dict = {"stage": stage, "status": status}
        if message is not None:
            fields["message"] = message
        _history_update(str(request_id), **fields)


def _failure_category_for_error(message: str) -> str:
    text = str(message or "")
    # llama.cpp emits normal startup progress such as
    # ``load_tensors: loading model tensors...`` and
    # ``load_tensors: tensor_split = ...``. Those lines describe successful
    # progress, not a placement-plan failure, so strip them before matching
    # broad placement tokens.
    cleaned = re.sub(
        r"(?im)^\s*load_tensors\b[^\n]*$",
        " ",
        text,
    )
    cleaned = re.sub(r"(?i)\bload_tensors\b[^\n]*", " ", cleaned)
    cleaned = re.sub(
        r"(?i)\b(?:loading|loaded)\s+(?:\d+\s+)?model\s+tensors?\b[^\n]*",
        " ",
        cleaned,
    )
    lower = cleaned.lower()
    if not lower.strip():
        lower = text.lower()
    # Explicit timeout / stall signals (including the bounded health poll
    # exhausting its wait budget while the child process is still alive).
    if (
        any(
            token in lower
            for token in (
                "timed out",
                "timeout",
                "time limit",
                "deadline exceeded",
                "no progress",
                "no-progress",
                "stalled",
                "made no progress",
            )
        )
        or re.search(
            r"did not become ready\s*\(\s*exit\s+none\s*\)",
            lower,
        )
    ):
        return "timeout"
    if "allocation plan" in lower:
        return "allocation_plan"
    if any(token in lower for token in ("memory", "admission", "allocat", "capacity", "deficit", "does not fit", "out of memory")):
        return "resources"
    if any(token in lower for token in ("placement", "split", "plan")) or re.search(
        r"\btensors?\b", lower
    ):
        return "allocation_plan"
    if any(token in lower for token in ("worker", "handshake", "rpc", "connect")):
        return "worker_connection"
    # Early exit / termination / generic startup failures are not planning
    # errors and should fall back to the dispatch-log diagnostic advice.
    if any(
        token in lower
        for token in (
            "did not become ready",
            "failed to start",
            "failed to launch",
            "startup fail",
            "startup error",
            "early exit",
            "exited early",
            "terminated",
            "killed",
            "crashed",
            "exited with",
            "exit code",
        )
    ):
        return "load_failed"
    if any(token in lower for token in ("context", "gguf", "model")):
        return "model_validation"
    return "load_failed"


def _mark_job_cancelled() -> None:
    now = time.time()
    with _lock:
        _job.update(
            running=False,
            ok=False,
            cancelled=True,
            cancel_requested=True,
            message="Load cancelled by operator.",
            stage=load_lifecycle.STAGE_CANCELLED,
            finished_at=now,
            updated_at=now,
            hint=load_lifecycle.FAILURE_HINTS.get("cancelled"),
            failure=load_lifecycle.failure_metadata(
                "Load cancelled by operator.",
                category="cancelled",
                stage=load_lifecycle.STAGE_CANCELLED,
            ),
        )


def request_job_cancel() -> dict:
    """Request cooperative cancellation of the active load job."""
    with _lock:
        if not _job.get("running"):
            return {
                "ok": True,
                "cancelled": False,
                "message": "No active load job to cancel.",
            }
        _job["cancel_requested"] = True
        action = str(_job.get("action") or "")
    CANCEL_LOAD.set()
    return {
        "ok": True,
        "cancelled": True,
        "action": action,
        "message": "Cancellation requested; the active job will stop at the next safe checkpoint.",
    }


def _load_diagnostics_for_history(request_id: str | None) -> dict:
    """Collect structured load-attempt diagnostics for deployment history."""
    try:
        diagnostics = last_load_diagnostics()
    except Exception:  # noqa: BLE001
        return {}
    if not isinstance(diagnostics, Mapping):
        return {}
    diag_id = diagnostics.get("deployment_id")
    if not request_id or str(diag_id or "") != str(request_id):
        return {}
    raw_attempts = diagnostics.get("attempts")
    attempts = (
        [dict(item) for item in raw_attempts if isinstance(item, Mapping)]
        if isinstance(raw_attempts, list)
        else []
    )
    last_attempt = attempts[-1] if attempts else {}
    recovery = diagnostics.get("recovery")
    if isinstance(recovery, Mapping):
        recovery = dict(recovery)
    else:
        recovery = None
    exit_code = last_attempt.get("exit_code")
    if exit_code is None and isinstance(last_attempt.get("cleanup"), Mapping):
        exit_code = last_attempt["cleanup"].get("exit_code")
    cleanup_map = (
        last_attempt.get("cleanup")
        if isinstance(last_attempt.get("cleanup"), Mapping)
        else {}
    )
    exit_reason = last_attempt.get("reason") or last_attempt.get("cleanup_reason") or cleanup_map.get("reason")
    timed_out = bool(last_attempt.get("timed_out")) or any(
        bool(item.get("timed_out")) for item in attempts
    )
    def _copy_diag(key: str) -> object:
        value = diagnostics.get(key)
        if isinstance(value, Mapping):
            return copy.deepcopy(dict(value))
        if isinstance(value, list):
            return copy.deepcopy(list(value))
        return value
    return {
        "deployment_id": diag_id,
        "model_id": diagnostics.get("model_id"),
        "model_path": diagnostics.get("model_path"),
        "attempts": attempts,
        "exit_code": exit_code,
        "exit_reason": exit_reason,
        "reason": exit_reason,
        "cleanup_reason": last_attempt.get("cleanup_reason") or cleanup_map.get("reason"),
        "timed_out": timed_out,
        "recovery": recovery,
        "stall_diagnostics": _copy_diag("stall_diagnostics"),
        "failed_endpoint": diagnostics.get("failed_endpoint"),
        "failure_category": diagnostics.get("failure_category"),
        "final_failure_category": diagnostics.get("final_failure_category"),
        "failed_phase": diagnostics.get("failed_phase"),
        "last_progress": _copy_diag("last_progress"),
        "retry_result": _copy_diag("retry_result"),
        "final_placement": _copy_diag("final_placement"),
        "excluded_endpoints": _copy_diag("excluded_endpoints") or [],
        "classification": _copy_diag("classification"),
    }


def _clear_cached_worker_failure_entries(endpoints: list[str] | None = None) -> None:
    """Drop cached protocol failure entries on cleanup/restart/disconnect."""
    if endpoints is None:
        with _lock:
            _cache["rpc_probe_failures"] = {}
    else:
        _clear_rpc_probe_failures(endpoints)


def _scrub_cached_protocol_evidence(state: Mapping | None, endpoints: list[str] | None = None) -> dict | None:
    if not isinstance(state, Mapping):
        return None
    result = copy.deepcopy(dict(state))
    endpoint_filter = (
        {_normalized_endpoint(ep) for ep in endpoints if str(ep or "").strip()}
        if endpoints is not None
        else None
    )

    def matches(row: Mapping) -> bool:
        if endpoint_filter is None:
            return True
        endpoint = str(row.get("endpoint") or "")
        host = ""
        parsed = endpoint_host_port(endpoint)
        if parsed:
            host = parsed[0].strip("[]").lower()
        hosts = {
            str(row.get(key) or "").strip().strip("[]").lower()
            for key in ("ip", "host", "lan_ip", "tailscale_ip")
            if str(row.get(key) or "").strip()
        }
        if endpoint and _normalized_endpoint(endpoint) in endpoint_filter:
            return True
        for filtered in endpoint_filter:
            parsed_filtered = endpoint_host_port(filtered)
            filtered_host = parsed_filtered[0].strip("[]").lower() if parsed_filtered else ""
            if filtered_host and (filtered_host == host or filtered_host in hosts):
                return True
        return False

    def scrub_protocol(row: dict) -> None:
        row.pop("probe_failure", None)
        if isinstance(row.get("device_state"), dict):
            ds = row["device_state"]
            ds.pop("probe_failure", None)
        protocol = row.get("protocol") if isinstance(row.get("protocol"), Mapping) else {}
        if row.get("protocol_fresh") is True and protocol.get("fresh") is True and row.get("protocol_mismatch") is not True:
            return
        row["protocol_mismatch"] = False
        row["rpc_protocol_mismatch"] = False
        row["protocol_status"] = "unknown"
        row["protocol_reason"] = ""
        row["rpc_compatible"] = None
        if isinstance(row.get("protocol"), dict):
            row["protocol"].update(
                {
                    "compatible": None,
                    "mismatch": False,
                    "status": "unknown",
                    "reason": "",
                    "detail": "",
                    "fresh": False,
                }
            )

    for key in ("machines", "workers_status", "rpc", "worker_ladder"):
        rows = result.get(key)
        if not isinstance(rows, list):
            continue
        for row in rows:
            if isinstance(row, dict) and matches(row):
                scrub_protocol(row)
    accounting = result.get("memory_accounting")
    if isinstance(accounting, dict):
        for key in ("endpoints", "excluded", "mobile_candidates"):
            rows = accounting.get(key)
            if isinstance(rows, list):
                for row in rows:
                    if isinstance(row, dict) and matches(row):
                        scrub_protocol(row)
    return result


def _clear_cached_runtime_placement_evidence() -> None:
    """Remove active placement / stale actual-layer evidence from cached state."""
    with _lock:
        cached = _cache.get("state")
    if not isinstance(cached, Mapping):
        return
    result = copy.deepcopy(dict(cached))
    llama = result.get("llama")
    if isinstance(llama, dict):
        llama.update(
            {
                "running": False,
                "ready": False,
                "healthy": False,
                "placement": None,
                "actual_allocation": None,
                "actual": None,
                "placement_verification": "unavailable",
            }
        )
    devices_state = result.get("device_state")
    if isinstance(devices_state, dict):
        if isinstance(devices_state.get("placement"), dict):
            devices_state["placement"].update(
                {
                    "active": False,
                    "active_endpoints": [],
                    "observed_at": None,
                    "source": None,
                    "verification": "unavailable",
                }
            )
        devices_state["active_members"] = []
        devices_state["placement_observed_at"] = None
    for item in result.get("machines") or []:
        if not isinstance(item, dict):
            continue
        item["active_member"] = False
        item["serving"] = False
        if item.get("inference_member"):
            item["inference_member"] = False
        item["layer_actual"] = None
        item["layer_actual_parts"] = []
        item["actual_layers"] = None
        item["layer_share"] = None if not item.get("planned_layers") else item.get("layer_share")
        ds = item.get("device_state")
        if isinstance(ds, dict):
            ds["active_member"] = False
            ds["inference_member"] = False
            ds["serving"] = False
            if ds.get("state") == "serving":
                ds["state"] = "standby" if item.get("worker") == "up" else "offline"
            ds["placement_observed_at"] = None
            ds["actual_layers"] = None
            if isinstance(ds.get("freshness"), dict):
                ds["freshness"]["active_member"] = False
                ds["freshness"]["serving"] = False
                ds["freshness"]["placement_observed_at"] = None
    for row in result.get("workers_status") or []:
        if isinstance(row, dict):
            row["active_placement"] = False
            row["active_member"] = False
            row["serving"] = False
            row["inference_member"] = False
    for row in result.get("rpc") or []:
        if isinstance(row, dict):
            row["active_placement"] = False
            row["serving"] = False
            row["selected"] = False
            row["actual_layers"] = None
            row["planned_layers"] = 0
            row["layers"] = 0
            row["layer_range"] = None
    result["inference_members"] = [ep for ep in worker_states.inference_membership() if worker_states.is_explicitly_qualified(ep)]
    with _lock:
        _cache["state"] = result


def _scrub_cached_disconnected_worker(endpoints: list[str]) -> None:
    if not endpoints:
        return
    endpoint_filter = {_normalized_endpoint(ep) for ep in endpoints if str(ep or "").strip()}
    with _lock:
        cached = _cache.get("state")
    if not isinstance(cached, Mapping):
        return
    result = copy.deepcopy(dict(cached))

    def matches(row: Mapping) -> bool:
        endpoint = str(row.get("endpoint") or "")
        if endpoint and _normalized_endpoint(endpoint) in endpoint_filter:
            return True
        return False

    def clear_row(row: dict) -> None:
        row["active_placement"] = False
        row["active_member"] = False
        row["serving"] = False
        row["inference_member"] = False
        row["layer_actual"] = None
        row["layer_actual_parts"] = []
        row["actual_layers"] = None
        row["planned_layers"] = 0
        row["layers"] = 0
        row["layer_range"] = None
        ds = row.get("device_state")
        if isinstance(ds, dict):
            ds["active_member"] = False
            ds["serving"] = False
            ds["inference_member"] = False
            if ds.get("state") == "serving":
                ds["state"] = "offline"
            ds["placement_observed_at"] = None
            ds["actual_layers"] = None
            if isinstance(ds.get("freshness"), dict):
                ds["freshness"]["active_member"] = False
                ds["freshness"]["serving"] = False
                ds["freshness"]["placement_observed_at"] = None

    for key in ("machines", "workers_status", "rpc"):
        for row in result.get(key) or []:
            if isinstance(row, dict) and matches(row):
                clear_row(row)
    devices_state = result.get("device_state")
    if isinstance(devices_state, dict):
        active_members = [
            ep for ep in (devices_state.get("active_members") or [])
            if _normalized_endpoint(str(ep)) not in endpoint_filter
        ]
        devices_state["active_members"] = active_members
        if isinstance(devices_state.get("placement"), dict):
            endpoints_now = [
                ep for ep in (devices_state["placement"].get("active_endpoints") or [])
                if _normalized_endpoint(str(ep)) not in endpoint_filter
            ]
            devices_state["placement"]["active_endpoints"] = endpoints_now
            if not endpoints_now:
                devices_state["placement"]["active"] = False
                devices_state["placement"]["observed_at"] = None
    scrubbed = _scrub_cached_protocol_evidence(result, endpoints)
    if scrubbed is not None:
        with _lock:
            _cache["state"] = scrubbed
    _invalidate_state_cache()


def _clear_runtime_failure_evidence(*, clear_placement: bool = True, endpoints: list[str] | None = None) -> None:
    _clear_cached_worker_failure_entries(endpoints)
    with _lock:
        cached = _cache.get("state")
    scrubbed = _scrub_cached_protocol_evidence(cached, endpoints)
    if scrubbed is not None:
        with _lock:
            _cache["state"] = scrubbed
    if clear_placement:
        _clear_cached_runtime_placement_evidence()
        # Failed deployments invalidate the previously cached plan so the UI
        # cannot present stale placement as current.
        with _lock:
            _cache["schedule_plan"] = None
            if isinstance(_cache.get("state"), dict):
                _cache["state"] = dict(_cache["state"])
                _cache["state"]["schedule_plan"] = None
                _cache["state"]["placement_preview"] = None
    _invalidate_state_cache()


def run_job(
    action: str,
    model: str = "",
    ctx: int = 2048,
    schedule_mode: str | None = None,
    profile_name: str | None = None,
    request_id: str | None = None,
) -> None:
    _invalidate_state_cache()
    now = time.time()
    initial_stage = (
        load_lifecycle.STAGE_INITIALIZING_CONTEXT
        if action == "llama_unload"
        else load_lifecycle.STAGE_VALIDATING_MODEL
    )
    with _lock:
        _job.update(
            stage=initial_stage,
            started_at=_job.get("started_at") or now,
            finished_at=None,
            updated_at=now,
            request_id=request_id,
            cancel_requested=False,
            cancelled=False,
            hint=None,
            failure=None,
        )
        active_request_id = request_id
    _update_job_stage(
        initial_stage,
        (
            "Unloading coordinator model…"
            if action == "llama_unload"
            else "Validating model path and GGUF metadata…"
        ),
    )
    resolved_placement_verification = None
    try:
        if CANCEL_LOAD.is_set():
            raise JobCancelled()
        if action == "start":
            message = start_ollama()
        elif action == "load":
            message = load_model(model)
        elif action == "llama_load":
            with _lock:
                phone_hosts = set(_cache.get("phone_hosts") or set())
                cached_state = _cache.get("state")
                mode = normalize_schedule_mode(schedule_mode or _cache.get("schedule_mode"))
                _cache["schedule_mode"] = mode
                if model:
                    _cache["schedule_model"] = model
            if isinstance(cached_state, Mapping):
                phone_hosts |= _state_phone_hosts(cached_state)
            profile = configured_launch_profile(profile_name)
            refresh_scope = profile_refresh_scope(profile)
            if PHONE_HOST:
                phone_hosts.add(PHONE_HOST)
            _update_job_stage(
                load_lifecycle.STAGE_CHECKING_RESOURCES,
                "Checking worker memory and placement capacity…",
            )
            if CANCEL_LOAD.is_set():
                raise JobCancelled()
            _update_job_stage(
                load_lifecycle.STAGE_PLANNING_ALLOCATION,
                "Planning layer allocation and validating admission…",
            )
            core_rpc_targets = lambda: launch_rpc_targets(scope=refresh_scope)
            core_refresh_rpc = lambda force=False: refresh_rpc(
                force=force, scope=refresh_scope
            )

            def _joint_list_devices_capped(targets: str) -> list[dict]:
                return _reconcile_launch_devices(
                    _list_rpc_devices(targets),
                    phone_hosts,
                )

            _update_job_stage(
                load_job_first_stage(action),
                "Connecting workers and loading model…",
            )
            load_kwargs = {
                "rpc_targets": core_rpc_targets,
                "refresh_rpc": core_refresh_rpc,
                "phone_hosts": phone_hosts,
                "schedule_mode": mode,
                "joint_list_devices": _joint_list_devices_capped,
                "profile": profile,
                "load_failure_observer": observe_load_failure,
                "wait_timeout": LLAMA_LOAD_TIMEOUT,
                "stage_observer": _update_job_stage,
                "cancel_check": CANCEL_LOAD.is_set,
                "canary_runner": run_inference_canary,
                "mobile_canary_runner": mobile_canary.run_mobile_model_canary,
                "deployment_id": active_request_id,
                "coordinator_memory": _current_coordinator_memory(),
                "progress_worker_telemetry_provider": _load_progress_worker_telemetry,
            }
            try:
                message = load_llama_model(
                    model,
                    ctx,
                    **load_kwargs,
                )
            except TypeError as exc:
                # Preserve compatibility with test doubles patched onto
                # server.load_llama_model that only accept the historical kwargs.
                extra_kwargs = (
                    "stage_observer",
                    "cancel_check",
                    "canary_runner",
                    "mobile_canary_runner",
                    "deployment_id",
                    "coordinator_memory",
                    "progress_worker_telemetry_provider",
                )
                if not any(name in str(exc) for name in extra_kwargs):
                    raise
                minimal = {
                    key: value
                    for key, value in load_kwargs.items()
                    if key not in set(extra_kwargs)
                }
                message = load_llama_model(model, ctx, **minimal)
            if CANCEL_LOAD.is_set():
                try:
                    unload_llama()
                except Exception:  # noqa: BLE001
                    pass
                raise JobCancelled()
            try:
                status_after_load = llama_status()
            except Exception:  # noqa: BLE001
                status_after_load = {}
            resolved_placement_verification = (
                status_after_load.get("placement_verification")
                if isinstance(status_after_load, Mapping)
                else None
            )
        elif action == "llama_unload":
            message = unload_llama()
        else:
            raise ValueError(action)
        if action in {"llama_load", "llama_unload"}:
            _clear_runtime_failure_evidence(clear_placement=(action == "llama_unload"))
        finished = time.time()
        with _lock:
            _job.update(
                running=False,
                ok=True,
                message=message,
                stage=load_lifecycle.STAGE_READY if action == "llama_load" else _job.get("stage"),
                finished_at=finished,
                updated_at=finished,
                cancel_requested=False,
                cancelled=False,
                hint=None,
                failure=None,
            )
            if action == "llama_load" and isinstance(_cache.get("state"), dict):
                # Publish the accepted model immediately. Full placement and
                # worker telemetry are refreshed asynchronously below.
                state = _cache["state"]
                live = dict(state.get("llama") or {})
                live.update(
                    running=True,
                    ready=True,
                    healthy=True,
                    model=model,
                    state_source="live_process",
                    placement_verification=resolved_placement_verification or "unavailable",
                )
                state["llama"] = live
        if action == "llama_load":
            actual_layers = None
            try:
                status_snapshot = llama_status()
            except Exception:  # noqa: BLE001
                status_snapshot = {}
            if isinstance(status_snapshot, Mapping):
                actual_alloc = status_snapshot.get("actual_allocation") or status_snapshot.get("actual") or {}
                devices = actual_alloc.get("devices") if isinstance(actual_alloc, Mapping) else None
                if isinstance(devices, list) and devices:
                    rows = {}
                    for device in devices:
                        if not isinstance(device, Mapping):
                            continue
                        key = str(device.get("id") or device.get("endpoint") or "").strip()
                        if key and device.get("layers") is not None:
                            rows[key] = device.get("layers")
                    if rows:
                        actual_layers = rows
            success_diag = _load_diagnostics_for_history(active_request_id)
            success_extra: dict = {}
            if isinstance(status_snapshot, Mapping):
                log_tail = status_snapshot.get("log_tail")
                allocation_log = status_snapshot.get("allocation_log")
                if isinstance(log_tail, list) and log_tail:
                    success_extra["log_tail"] = list(log_tail)
                if isinstance(allocation_log, list) and allocation_log:
                    success_extra["allocation_log"] = list(allocation_log)
            if success_diag.get("attempts") and any(
                item.get("status") in {"failed", "cancelled"}
                for item in success_diag["attempts"]
                if isinstance(item, Mapping)
            ):
                success_extra["attempts"] = success_diag["attempts"]
                success_extra["deployment_id"] = active_request_id
            has_stall_recovery = any(
                success_diag.get(key) is not None
                for key in (
                    "stall_diagnostics",
                    "retry_result",
                    "failed_endpoint",
                    "failure_category",
                    "failed_phase",
                    "last_progress",
                    "final_placement",
                )
            )
            if has_stall_recovery:
                for key in (
                    "stall_diagnostics",
                    "failed_endpoint",
                    "failure_category",
                    "final_failure_category",
                    "failed_phase",
                    "last_progress",
                    "retry_result",
                    "final_placement",
                    "excluded_endpoints",
                    "classification",
                ):
                    success_extra[key] = success_diag.get(key)
                if success_diag.get("attempts"):
                    success_extra["attempts"] = success_diag["attempts"]
                    success_extra["deployment_id"] = active_request_id
            _history_update(
                active_request_id,
                stage=load_lifecycle.STAGE_READY,
                status="completed",
                message=message,
                placement_verification=resolved_placement_verification,
                profile=profile_name or LAUNCH_PROFILE_NAME,
                layers=actual_layers,
                **({"extra": success_extra} if success_extra else {}),
            )
            _history_finish(
                active_request_id,
                "completed",
                message=message,
                placement_verification=resolved_placement_verification,
                **({"extra": success_extra} if success_extra else {}),
            )
            _refresh_job_load_progress()
        elif action == "llama_unload":
            _history_update(
                active_request_id,
                stage=load_lifecycle.STAGE_READY,
                status="completed",
                message=message,
            )
            _history_finish(active_request_id, "completed", message=message)
        _invalidate_state_cache()
        _schedule_post_job_refresh()
    except (JobCancelled, LoadCancelled):
        _mark_job_cancelled()
        _clear_runtime_failure_evidence(clear_placement=True)
        with _lock:
            cancelled_message = _job.get("message")
            cancelled_hint = _job.get("hint")
        cancel_diag = _load_diagnostics_for_history(active_request_id)
        cancel_extra = {
            "cancelled": True,
            "attempts": cancel_diag.get("attempts") or [],
            "exit_code": cancel_diag.get("exit_code"),
            "exit_reason": cancel_diag.get("exit_reason") or "cancelled",
            "timed_out": bool(cancel_diag.get("timed_out")),
            "model_path": cancel_diag.get("model_path"),
            "stall_diagnostics": cancel_diag.get("stall_diagnostics"),
            "failed_endpoint": cancel_diag.get("failed_endpoint"),
            "failure_category": cancel_diag.get("failure_category") or "cancelled",
            "final_failure_category": "cancelled",
            "failed_phase": cancel_diag.get("failed_phase"),
            "last_progress": cancel_diag.get("last_progress"),
            "retry_result": cancel_diag.get("retry_result"),
            "final_placement": cancel_diag.get("final_placement"),
            "excluded_endpoints": cancel_diag.get("excluded_endpoints") or [],
            "classification": cancel_diag.get("classification"),
        }
        _history_finish(
            active_request_id,
            "cancelled",
            message=str(cancelled_message or "Load cancelled by operator."),
            error=str(cancelled_message or "Load cancelled by operator."),
            hint=cancelled_hint,
            extra=cancel_extra,
        )
        _refresh_job_load_progress()
        _invalidate_state_cache()
        _schedule_post_job_refresh()
    except Exception as exc:  # noqa: BLE001 - surface the failure in the dashboard
        _clear_runtime_failure_evidence(clear_placement=True)
        message = str(exc)
        with _lock:
            current_stage = _job.get("stage") or load_lifecycle.STAGE_VALIDATING_MODEL
        failure_diag = _load_diagnostics_for_history(active_request_id)
        diagnostics_category = (
            failure_diag.get("final_failure_category")
            or failure_diag.get("failure_category")
        )
        if isinstance(diagnostics_category, str) and diagnostics_category.strip():
            category = diagnostics_category.strip()
        else:
            category = _failure_category_for_error(message)
        recovery_info = getattr(exc, "recovery_result", None)
        if not isinstance(recovery_info, Mapping):
            recovery_info = failure_diag.get("recovery")
        if isinstance(recovery_info, Mapping):
            recovery_info = dict(recovery_info)
        else:
            recovery_info = None
        failed_phase = (
            failure_diag.get("failed_phase")
            or failure_diag.get("failed_stage")
            or current_stage
        )
        failure_details = {
            "attempts": failure_diag.get("attempts") or [],
            "exit_code": failure_diag.get("exit_code"),
            "exit_reason": failure_diag.get("exit_reason"),
            "reason": failure_diag.get("reason") or failure_diag.get("exit_reason"),
            "cleanup_reason": failure_diag.get("cleanup_reason"),
            "timed_out": bool(failure_diag.get("timed_out")),
            "model_id": failure_diag.get("model_id"),
            "model_path": failure_diag.get("model_path"),
            "deployment_id": active_request_id,
            "failed_phase": failed_phase,
            "failure_category": failure_diag.get("failure_category"),
            "final_failure_category": failure_diag.get("final_failure_category"),
            "failed_endpoint": failure_diag.get("failed_endpoint"),
            "stall_diagnostics": failure_diag.get("stall_diagnostics"),
            "last_progress": failure_diag.get("last_progress"),
            "retry_result": failure_diag.get("retry_result"),
            "final_placement": failure_diag.get("final_placement"),
            "excluded_endpoints": failure_diag.get("excluded_endpoints") or [],
            "classification": failure_diag.get("classification"),
            "recovery": recovery_info,
        }
        failure = load_lifecycle.failure_metadata(
            message,
            category=category,
            stage=current_stage,
            details=failure_details,
        )
        finished = time.time()
        with _lock:
            _job.update(
                running=False,
                ok=False,
                message=message,
                stage=load_lifecycle.STAGE_FAILED,
                finished_at=finished,
                updated_at=finished,
                hint=failure.get("hint"),
                failure=failure,
                cancelled=CANCEL_LOAD.is_set(),
            )
        history_extra = {
            "failed_stage": current_stage,
            "failed_phase": failed_phase,
            "category": category,
            "attempts": failure_diag.get("attempts") or [],
            "exit_code": failure_diag.get("exit_code"),
            "exit_reason": failure_diag.get("exit_reason"),
            "reason": failure_diag.get("reason") or failure_diag.get("exit_reason"),
            "cleanup_reason": failure_diag.get("cleanup_reason"),
            "timed_out": bool(failure_diag.get("timed_out")),
            "deployment_id": active_request_id,
            "model_path": failure_diag.get("model_path"),
            "stall_diagnostics": failure_diag.get("stall_diagnostics"),
            "failed_endpoint": failure_diag.get("failed_endpoint"),
            "failure_category": failure_diag.get("failure_category") or category,
            "final_failure_category": failure_diag.get("final_failure_category") or category,
            "last_progress": failure_diag.get("last_progress"),
            "retry_result": failure_diag.get("retry_result"),
            "final_placement": failure_diag.get("final_placement"),
            "excluded_endpoints": failure_diag.get("excluded_endpoints") or [],
            "classification": failure_diag.get("classification"),
        }
        if recovery_info is not None:
            history_extra["recovery"] = recovery_info
        _history_finish(
            active_request_id,
            "failed",
            message=message,
            error=message,
            hint=failure.get("hint"),
            extra=history_extra,
        )
        _refresh_job_load_progress()
        _invalidate_state_cache()
        _schedule_post_job_refresh()


def load_job_first_stage(action: str) -> str:
    if action == "llama_unload":
        return load_lifecycle.STAGE_INITIALIZING_CONTEXT
    return load_lifecycle.STAGE_CONNECTING_WORKERS


def llama_load_body(data: dict) -> tuple[str, int, str | None]:
    model = data.get("model") or ""
    if not isinstance(model, str) or not model or len(model) > 260:
        raise ValueError("Choose a model first.")
    raw_ctx = data.get("ctx", 2048)
    try:
        ctx = int(raw_ctx)
    except (TypeError, ValueError) as exc:
        raise ValueError("Context must be a number.") from exc
    mode = None
    if data.get("schedule_mode") is not None or data.get("mode") is not None:
        mode = normalize_schedule_mode(
            data.get("schedule_mode") if data.get("schedule_mode") is not None else data.get("mode")
        )
    return model, ctx, mode


def llama_load_profile(data: dict) -> str | None:
    """Optional explicit profile override for an operator load request."""
    raw = data.get("profile")
    if raw is None or raw == "":
        return None
    if not isinstance(raw, str):
        raise ValueError("Profile must be 'core' or 'server-only'.")
    selected = raw.strip().lower()
    if selected not in {CORE_PROFILE_NAME, SERVER_ONLY_PROFILE_NAME}:
        raise ValueError("Profile must be 'core' or 'server-only'.")
    return selected


def reset_work_limits_for_tests() -> None:
    global _work_slots
    _work_slots = threading.BoundedSemaphore(MAX_CONCURRENT_JOBS)


def try_acquire_work() -> bool:
    return _work_slots.acquire(blocking=False)


def release_work() -> None:
    _work_slots.release()


def origin_allowed(origin: str | None, host: str | None) -> bool:
    """Browsers send Origin. Missing Origin is a non-browser client on loopback."""
    if not origin:
        return True
    expected_host = (host or f"{HOST}:{PORT}").strip()
    schemes = {"https"} if TLS_CERT and TLS_KEY else {"http"}
    allowed = {
        f"{scheme}://{candidate}"
        for scheme in schemes
        for candidate in (expected_host, f"127.0.0.1:{PORT}", f"localhost:{PORT}")
    }
    return origin.rstrip("/") in allowed


def parse_json_object(raw: bytes) -> dict:
    data = json.loads(raw.decode() or "{}")
    if not isinstance(data, dict):
        raise ValueError("JSON object required.")
    return data


def validate_chat_messages(messages: object) -> None:
    if not isinstance(messages, list) or not messages or len(messages) > MAX_MESSAGES:
        raise ValueError("Choose a loaded model and send a message.")
    for msg in messages:
        if not isinstance(msg, dict):
            raise ValueError("Each message must be an object.")
        role = msg.get("role")
        content = msg.get("content")
        if role not in {"system", "user", "assistant"} or not isinstance(content, str):
            raise ValueError("Each message needs a role and text content.")
        if len(content) > MAX_MESSAGE_CHARS:
            raise ValueError("A message is too long.")


class ChatContextError(ValueError):
    def __init__(
        self,
        message: str,
        *,
        context_limit: int | None,
        required_tokens: int | None,
    ) -> None:
        super().__init__(message)
        self.context_limit = context_limit
        self.required_tokens = required_tokens


def _positive_token_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, float):
        return int(value) if value.is_integer() and value > 0 else None
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit():
            parsed = int(text)
            return parsed if parsed > 0 else None
    return None


def _context_from_mapping(mapping: object, keys: tuple[str, ...]) -> int | None:
    if not isinstance(mapping, dict):
        return None
    for key in keys:
        value = _positive_token_int(mapping.get(key))
        if value is not None:
            return value
    return None


def _effective_context_from_props(props: object) -> int | None:
    if not isinstance(props, dict):
        return None
    for section_key in ("default_generation_settings", "generation_settings"):
        section = props.get(section_key)
        value = _context_from_mapping(
            section,
            ("n_ctx", "context_size", "ctx_size", "context_length"),
        )
        if value is not None:
            return value
    value = _context_from_mapping(
        props,
        ("n_ctx", "effective_context", "context_size", "ctx_size"),
    )
    if value is not None:
        return value
    model_info = props.get("model_info")
    if isinstance(model_info, dict):
        value = _context_from_mapping(
            model_info,
            ("n_ctx", "n_ctx_train", "context_length", "context_size"),
        )
        if value is not None:
            return value
        for key, item in model_info.items():
            if str(key).endswith(".context_length"):
                value = _positive_token_int(item)
                if value is not None:
                    return value
    return None


def _fetch_llama_props(timeout: float = 2.0) -> dict | None:
    try:
        with urllib.request.urlopen(f"{llama_base_url()}/props", timeout=timeout) as response:
            raw = response.read()
    except Exception:  # noqa: BLE001 - /props is an optional capability probe
        return None
    try:
        text = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
        data = json.loads(text)
    except (TypeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _llama_effective_context(status: dict) -> int | None:
    """Return the smallest runtime/trained context bound reported for the loaded server."""
    info = status.get("model_info") if isinstance(status.get("model_info"), dict) else {}
    candidates: list[int] = []
    for source in (status, info):
        if not isinstance(source, dict):
            continue
        for key in ("effective_context", "n_ctx", "context_size", "ctx_size"):
            value = _positive_token_int(source.get(key))
            if value is not None:
                candidates.append(value)
        if source is info:
            for key in ("ctx", "ctx_train", "n_ctx_train"):
                value = _positive_token_int(source.get(key))
                if value is not None:
                    candidates.append(value)
    props = status.get("props") if isinstance(status.get("props"), dict) else None
    if props is None:
        props = _fetch_llama_props()
    value = _effective_context_from_props(props)
    if value is not None:
        candidates.append(value)
    return min(candidates) if candidates else None


def estimate_text_tokens(text: object) -> int:
    value = str(text or "")
    if not value:
        return 0
    return max(
        1,
        (len(value) + CHAT_TOKEN_ESTIMATE_CHARS - 1) // CHAT_TOKEN_ESTIMATE_CHARS,
    )


def estimate_chat_tokens(messages: list) -> int:
    total = CHAT_REQUEST_OVERHEAD_TOKENS
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        total += CHAT_MESSAGE_OVERHEAD_TOKENS + estimate_text_tokens(msg.get("content"))
    return total


def fit_chat_messages_to_context(
    messages: list,
    context_limit: int | None,
    *,
    model: str = "",
) -> tuple[list[dict], dict]:
    """Trim oldest history until the request fits, preserving system/latest user messages."""
    chat_messages = [
        {"role": msg["role"], "content": msg["content"]}
        for msg in messages
        if isinstance(msg, dict)
        and msg.get("role") in {"system", "user", "assistant"}
        and isinstance(msg.get("content"), str)
    ]
    if not chat_messages or context_limit is None or context_limit <= 0:
        return chat_messages, {
            "context_limit": context_limit if context_limit and context_limit > 0 else None,
            "estimated_tokens": estimate_chat_tokens(chat_messages),
            "trimmed_messages": 0,
        }
    budget = max(1, context_limit - CHAT_CONTEXT_SAFETY_MARGIN)
    latest_user = None
    for index, msg in enumerate(chat_messages):
        if msg["role"] == "user":
            latest_user = index
    protected = {
        index
        for index, msg in enumerate(chat_messages)
        if msg["role"] == "system"
    }
    if latest_user is None:
        protected.add(len(chat_messages) - 1)
    else:
        protected.update(range(latest_user, len(chat_messages)))
    protected_messages = [chat_messages[index] for index in sorted(protected)]
    required = estimate_chat_tokens(protected_messages)
    if required > budget:
        raise ChatContextError(
            "The latest message and system prompt do not fit the model context window.",
            context_limit=context_limit,
            required_tokens=required,
        )
    selected = set(protected)
    index = len(chat_messages) - 1
    while index >= 0:
        if index in selected:
            index -= 1
            continue
        msg = chat_messages[index]
        pair = None
        if (
            msg["role"] == "assistant"
            and index - 1 >= 0
            and (index - 1) not in selected
            and chat_messages[index - 1]["role"] == "user"
        ):
            pair = {index - 1, index}
        trial_indices = pair or {index}
        trial = sorted(selected | trial_indices)
        if estimate_chat_tokens([chat_messages[i] for i in trial]) <= budget:
            selected.update(trial_indices)
            index -= len(trial_indices)
        else:
            break
    trimmed = [chat_messages[index] for index in sorted(selected)]
    return trimmed, {
        "context_limit": context_limit,
        "estimated_tokens": estimate_chat_tokens(trimmed),
        "trimmed_messages": len(chat_messages) - len(trimmed),
    }


def _parse_upstream_context_error(detail: object) -> tuple[int | None, int | None] | None:
    text = str(detail or "")
    if not text:
        return None
    exact = re.search(
        r"request\s*\(\s*(\d+)\s*tokens?\s*\)\s*exceeds\s+the\s+available\s+context\s+size"
        r"\s*\(\s*(\d+)\s*tokens?\s*\)",
        text,
        re.IGNORECASE,
    )
    if exact:
        return int(exact.group(1)), int(exact.group(2))
    if not re.search(
        r"(?:exceeds?|exceeded|too\s+(?:long|small|short)|out\s+of\s+context).{0,80}"
        r"(?:context\s+(?:size|window|length)|n_ctx)"
        r"|(?:context\s+(?:size|window|length)|n_ctx).{0,80}"
        r"(?:exceeds?|exceeded|too\s+(?:long|small|short))",
        text,
        re.IGNORECASE | re.DOTALL,
    ):
        return None
    required_match = re.search(r"(\d+)\s*tokens?", text, re.IGNORECASE)
    limit_match = re.search(
        r"(?:available\s+context\s+size|context\s+(?:size|window|length)|n_ctx)"
        r"[^\d]{0,24}(\d+)",
        text,
        re.IGNORECASE,
    )
    required = int(required_match.group(1)) if required_match else None
    limit = int(limit_match.group(1)) if limit_match else None
    if required is not None and limit is not None and required == limit:
        required = None
    return required, limit


def _chat_context_error_payload(
    *,
    model: str,
    context_limit: int | None,
    required_tokens: int | None,
    reason: str,
    deployment: object = None,
) -> dict:
    fix = (
        "Load a model with a larger context window or increase the server context size; "
        "you can also clear older chat history, remove or shorten attachments, "
        "or send a shorter message."
    )
    if context_limit:
        if reason == "upstream":
            required_text = (
                f" ({required_tokens} tokens required)" if required_tokens else ""
            )
            message = (
                f"The request exceeded the loaded model's {context_limit}-token "
                f"context window{required_text}. {fix}"
            )
        else:
            message = (
                "Even after trimming older chat history, the latest message and system "
                f"prompt need about {required_tokens} tokens, but the loaded model only "
                f"has {context_limit} tokens of context. {fix}"
            )
    else:
        message = f"The request exceeds the loaded model's context window. {fix}"
    payload = {
        "error": message,
        "code": "context_limit_exceeded",
        "model": model or None,
        "context_limit": context_limit,
        "estimated_tokens": required_tokens,
        "fix": fix,
    }
    if deployment is not None:
        payload["deployment"] = deployment
    return payload


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return

    def _send(self, code: int, payload: dict | str, content_type: str, extra_headers: dict[str, str] | None = None) -> None:
        body = payload if isinstance(payload, bytes) else (
            payload.encode() if isinstance(payload, str) else json.dumps(payload).encode()
        )
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path, content_type: str) -> None:
        if not path.is_file():
            self._send(404, {"error": "not found"}, "application/json")
            return
        size = path.stat().st_size
        start, end = 0, size - 1
        status = 200
        range_header = self.headers.get("Range")
        if range_header and range_header.startswith("bytes="):
            spec = range_header.split("=", 1)[1].split(",", 1)[0].strip()
            start_s, _, end_s = spec.partition("-")
            try:
                start = int(start_s) if start_s else 0
                end = int(end_s) if end_s else size - 1
            except ValueError:
                start, end = 0, size - 1
            end = min(end, size - 1)
            if start > end or start < 0:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            status = 206
        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with path.open("rb") as handle:
            handle.seek(start)
            remaining = length
            while remaining:
                chunk = handle.read(min(65536, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
                remaining -= len(chunk)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        headers = getattr(self, "headers", {})
        client_ip = getattr(self, "client_address", ("127.0.0.1", 0))[0]
        authorized = authorize_route_request(
            HOST,
            AUTH_TOKEN,
            self.path,
            "GET",
            headers.get("Authorization"),
            headers.get("Cookie"),
            client_ip,
            TRUSTED_NETWORKS,
            allow_trusted_networks_for_admin=ALLOW_TRUSTED_LAN_ADMIN,
        )
        if path.startswith("/api/") and path != "/api/auth/session" and not authorized:
            if is_admin_route(self.path, "GET"):
                self._send(401, _auth_required_payload(), "application/json")
            else:
                self._send(401, {"error": "dashboard authorization required"}, "application/json")
            return
        if path == "/login":
            login_authorized = authorize_admin_request(
                HOST,
                AUTH_TOKEN,
                headers.get("Authorization"),
                headers.get("Cookie"),
                client_ip,
                TRUSTED_NETWORKS,
                allow_trusted_networks_for_admin=ALLOW_TRUSTED_LAN_ADMIN,
            )
            if login_authorized:
                self.send_response(302)
                self.send_header("Location", "/")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return
            self._send(200, """<!doctype html><meta charset='utf-8'><title>Compute Kombinat login</title>
<style>body{font:16px system-ui;max-width:28rem;margin:15vh auto;background:#10140f;color:#f3e7bd;padding:2rem}input,button{font:inherit;padding:.6rem;margin:.4rem 0;width:100%}button{cursor:pointer}.remember{display:flex;align-items:center;gap:.5rem}.remember input{width:auto;margin:0}</style>
<h1>Compute Kombinat</h1><p>Enter the dashboard access token.</p><form id='f'><input id='t' type='password' autocomplete='current-password' required><label class='remember'><input id='r' type='checkbox' checked> Remember this workstation</label><button>Sign in</button></form><p id='e'></p><script>const form=document.getElementById('f'),field=document.getElementById('t'),remember=document.getElementById('r'),error=document.getElementById('e');form.addEventListener('submit',async event=>{event.preventDefault();const response=await fetch('/api/auth/session',{method:'POST',credentials:'same-origin',headers:{'Content-Type':'application/json'},body:JSON.stringify({token:field.value.trim(),remember:remember.checked})});if(response.ok)location.href='/';else error.textContent='Access denied';});</script>""", "text/html; charset=utf-8")
            return
        if path == "/api/auth/session":
            self._send(
                200,
                {"ok": True, "auth": _auth_status(headers, client_ip)},
                "application/json",
            )
            return
        if path == "/api/deployment-history":
            params = _query_params(self.path)
            try:
                payload = _deployment_history_list_payload(params)
            except ValueError as exc:
                self._send(400, {"ok": False, "error": str(exc)}, "application/json")
                return
            except Exception as exc:  # noqa: BLE001 - history reads should degrade cleanly
                self._send(500, {"ok": False, "error": str(exc)}, "application/json")
                return
            self._send(200, payload, "application/json")
            return
        if path == "/api/deployment-history/export":
            params = _query_params(self.path)
            try:
                payload = _deployment_history_export_payload(params)
            except ValueError as exc:
                self._send(400, {"ok": False, "error": str(exc)}, "application/json")
                return
            except Exception as exc:  # noqa: BLE001
                self._send(500, {"ok": False, "error": str(exc)}, "application/json")
                return
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            filename = f"deployment-history-{stamp}.json"
            self._send(
                200,
                payload,
                "application/json; charset=utf-8",
                {"Content-Disposition": f'attachment; filename="{filename}"'},
            )
            return
        if path.startswith("/api/deployment-history/"):
            request_id = _deployment_history_detail_id(path)
            if request_id is None:
                self._send(400, {"ok": False, "error": "invalid deployment id"}, "application/json")
                return
            record = DEPLOYMENT_HISTORY.get(request_id)
            if record is None:
                self._send(404, {"ok": False, "error": "deployment not found"}, "application/json")
                return
            detail = dashboard_presentation.history_detail(record)
            payload = {"ok": True, "schema_version": 1, "item": detail}
            for key, value in detail.items():
                payload.setdefault(key, value)
            self._send(200, payload, "application/json")
            return
        if path == "/api/mobile/policy":
            payload = mobile_policy.settings_api_payload()
            payload.update(
                {
                    "effective_policy": mobile_rpc_policy.policy_metadata(),
                    "runtime_monitor": mobile_runtime.runtime_snapshot(),
                }
            )
            self._send(200, payload, "application/json")
            return
        if path in ("/api/mobile/status", "/api/mobile/runtime"):
            policy_payload = mobile_policy.settings_api_payload()
            policy_payload.update(
                {
                    "schema_version": 1,
                    "ok": True,
                    "policy": policy_payload.get("settings"),
                    "settings": policy_payload.get("settings"),
                    "effective_policy": mobile_rpc_policy.policy_metadata(),
                    "runtime_monitor": mobile_runtime.runtime_snapshot(),
                    "monitor": mobile_runtime.runtime_snapshot(),
                    "worker_profiles": {
                        **mobile_worker_profiles.profiles_api_payload(),
                        "overhead_margin_mib": mobile_rpc_policy.mobile_overhead_margin_mib(),
                    },
                }
            )
            self._send(200, policy_payload, "application/json")
            return
        if path in ("/api/workers/mobile-profiles", "/api/mobile/profiles"):
            payload = mobile_worker_profiles.profiles_api_payload()
            payload["overhead_margin_mib"] = mobile_rpc_policy.mobile_overhead_margin_mib()
            payload["policy"] = mobile_policy.settings_api_payload()
            effective_devices: list[dict] = []
            try:
                worker_rows = _worker_registry_view()
            except Exception:  # noqa: BLE001
                worker_rows = []
            for row in worker_rows:
                if not isinstance(row, Mapping) or not mobile_rpc_policy.is_mobile_row(row):
                    continue
                effective = mobile_worker_profiles.effective_worker_overhead(
                    row,
                    overhead_margin_mib=mobile_rpc_policy.mobile_overhead_margin_mib(),
                )
                effective_devices.append(
                    {
                        "device_id": row.get("device_id") or row.get("worker_id"),
                        "endpoint": _registry_row_endpoints(row)[0] if _registry_row_endpoints(row) else None,
                        "effective": effective,
                    }
                )
            payload["effective_devices"] = effective_devices
            payload["defaults"] = mobile_worker_profiles.profiles_api_payload().get("default_profile")
            self._send(200, payload, "application/json")
            return
        if path == "/api/workers/qualifications":
            store = mobile_qualification.load_store()
            records = {}
            for endpoint, record in dict(store.get("endpoints") or {}).items():
                item = dict(record)
                gates = mobile_qualification.normalize_gates(item.get("gates"))
                item["gates"] = gates
                item["gate_breakdown"] = mobile_qualification.gate_breakdown(gates)
                item["gates_passed"] = (
                    mobile_qualification.gates_all_passed(gates)
                    if gates
                    else bool(item.get("gates_passed"))
                )
                item["required_gates"] = list(mobile_qualification.REQUIRED_GATE_IDS)
                records[endpoint] = item
            self._send(
                200,
                {
                    "ok": True,
                    "schema_version": store.get("schema_version"),
                    "updated_at": store.get("updated_at"),
                    "qualifications": records,
                    "records": records,
                    "endpoints": records,
                    "items": list(records.values()),
                    "required_gates": list(mobile_qualification.REQUIRED_GATE_IDS),
                    "count": len(records),
                },
                "application/json",
            )
            return
        if path == "/api/v1/workers":
            workers = _worker_registry_view()
            self._send(
                200,
                {
                    "schema_version": 1,
                    "workers": workers,
                    "registered_count": sum(1 for row in workers if not row.get("hydrated")),
                    "hydrated_count": sum(1 for row in workers if row.get("hydrated")),
                },
                "application/json",
            )
            return
        if path.startswith("/api/v1/workers/"):
            device_id = urllib.parse.unquote(path.rsplit("/", 1)[-1])
            row = next((item for item in _worker_registry_view() if item.get("device_id") == device_id), None)
            if row is None:
                self._send(404, {"error": "worker not found"}, "application/json")
            else:
                self._send(200, row, "application/json")
            return
        if path in ("/", "/index.html"):
            html = (ROOT / "index.html").read_text(encoding="utf-8")
            html = re.sub(r'<img class="emblem"[^>]*>', '<img class="emblem" src="/robot-emblem.png" alt="Compute Kombinat robot emblem">', html, count=1)
            html = html.replace('.emblem{width:62px;height:64px;', '.emblem{width:93px;height:96px;', 1)
            html = html.replace('.emblem{width:39px;height:44px}', '.emblem{width:59px;height:66px}', 1)
            self._send(200, html, "text/html; charset=utf-8")
            return
        if path == "/index.classic.html":
            html = (ROOT / "index.classic.html").read_text(encoding="utf-8")
            html = html.replace("%E2%98%AD", "")
            html = html.replace('<div class="emblem" aria-hidden="true">☭</div>', '<img class="emblem" src="/robot-emblem.png" alt="Compute Kombinat robot emblem">')
            self._send(200, html, "text/html; charset=utf-8")
            return
        if path == "/robot-emblem.svg":
            self._send_file(ROOT / "robot-emblem.svg", "image/svg+xml; charset=utf-8")
            return
        if path == "/robot-emblem.png":
            self._send_file(ROOT / "robot-emblem.png", "image/png")
            return
        if path == "/march.mp3":
            track = music_file()
            if track is None:
                self._send(404, {"error": "not found"}, "application/json")
                return
            self._send_file(track, _AUDIO_TYPES[track.suffix.lower()])
            return
        if path == "/api/backend_info":
            self._send(200, backend_info_payload(), "application/json")
            return
        if path == "/api/state":
            try:
                state = dict(current_state())
                state = _attach_load_progress_to_state(state)
                state["backend_info"] = backend_info_payload()
                state["auth"] = _auth_status(headers, client_ip)
                state["deployment_history"] = _history_recent(50)
                # Always derive the compact Operations presentation from the
                # final response state (including latest history) so existing
                # raw state keys remain unchanged for older clients.
                state["operations"] = dashboard_presentation.build_operations(state)
                self._send(200, state, "application/json")
            except Exception as exc:  # noqa: BLE001
                self._send(500, {"error": str(exc)}, "application/json")
            return
        if path == "/api/models":
            self._send(200, {
                "schema_version": 1,
                "models": _enriched_gguf_models(),
                "download": llama_status().get("download", {}),
                "models_dir": llama_status().get("models_dir"),
            }, "application/json")
            return
        if path == "/api/benchmark/status":
            self._send(200, benchmark_status_payload(), "application/json")
            return
        if path == "/api/benchmark/history":
            query = self.path.split("?", 1)[1] if "?" in self.path else ""
            params = urllib.parse.parse_qs(query)
            try:
                limit = int((params.get("limit") or ["100"])[0])
            except (TypeError, ValueError):
                limit = 100
            self._send(200, benchmark_history_payload(limit), "application/json")
            return
        if path == "/api/deployments/history":
            params = _query_params(self.path)
            try:
                limit = int(params.get("limit", "50") or "50")
            except (TypeError, ValueError):
                limit = 50
            limit = max(1, min(500, limit))
            self._send(
                200,
                {
                    "ok": True,
                    "schema_version": 1,
                    "deployments": _history_recent(limit),
                },
                "application/json",
            )
            return
        if path == "/api/placement/preview":
            params = _query_params(self.path)
            fallback_cache = _cache
            try:
                model_id, mode, ctx, auto = _preview_request_params(
                    {
                        **params,
                        "model": params.get("model"),
                    },
                    fallback_model=str(fallback_cache.get("schedule_model") or ""),
                    fallback_mode=str(fallback_cache.get("schedule_mode") or "fastest"),
                    fallback_ctx=int(fallback_cache.get("schedule_ctx") or 2048),
                    fallback_auto=bool(fallback_cache.get("auto_distribute", True)),
                )
            except ValueError as exc:
                self._send(
                    400,
                    {"ok": False, "available": False, "error": str(exc)},
                    "application/json",
                )
                return
            if not model_id:
                self._send(
                    400,
                    {"ok": False, "available": False, "error": "Choose a model first."},
                    "application/json",
                )
                return
            try:
                preview = _preview_for_state(
                    current_state(),
                    model_id,
                    mode=mode,
                    ctx=ctx,
                    auto_distribute=auto,
                )
            except Exception as exc:  # noqa: BLE001
                self._send(500, {"ok": False, "error": str(exc)}, "application/json")
                return
            self._send(200, preview, "application/json")
            return
        if path == "/api/layers/optimize":
            # GET returns the latest preview; optional query refreshes it.
            params = _query_params(self.path)
            if any(
                key in params
                for key in ("model", "mode", "ctx", "context", "auto_distribute")
            ):
                body: dict = {}
                for key in ("model", "mode", "ctx", "context", "auto_distribute"):
                    if key in params:
                        body[key] = params[key]
                self._with_slot(lambda: self._optimize_layers(body))
            else:
                self._optimize_layers_status()
            return
        self._send(404, {"error": "not found"}, "application/json")

    def _with_slot(self, action) -> None:
        if not try_acquire_work():
            self._send(
                429,
                {"error": "Too many requests in progress."},
                "application/json",
            )
            return
        try:
            action()
        finally:
            release_work()

    def do_POST(self) -> None:  # noqa: N802
        headers = getattr(self, "headers", {})
        if not origin_allowed(headers.get("Origin"), headers.get("Host")):
            self._send(403, {"error": "Cross-origin request refused."}, "application/json")
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self._send(400, {"error": "bad content length"}, "application/json")
            return
        if length < 0 or length > MAX_BODY_BYTES:
            self._send(413, {"error": "Request is too large."}, "application/json")
            return
        raw = self.rfile.read(length) if length else b"{}"
        try:
            data = parse_json_object(raw)
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
            self._send(400, {"error": "JSON object required."}, "application/json")
            return
        client_ip = getattr(self, "client_address", ("127.0.0.1", 0))[0]
        authorized = authorize_route_request(
            HOST,
            AUTH_TOKEN,
            self.path,
            "POST",
            headers.get("Authorization"),
            headers.get("Cookie"),
            client_ip,
            TRUSTED_NETWORKS,
            allow_trusted_networks_for_admin=ALLOW_TRUSTED_LAN_ADMIN,
        )
        if self.path == "/api/auth/session":
            supplied = str(data.get("token") or "").strip()
            if authorize_session_issuance(
                HOST,
                AUTH_TOKEN,
                supplied_token=supplied,
                authorization=headers.get("Authorization"),
                cookie_header=headers.get("Cookie"),
            ):
                remember = data.get("remember")
                remember_session = remember is True or (
                    isinstance(remember, str)
                    and remember.strip().lower() in {"1", "true", "yes", "on"}
                )
                ttl_seconds = resolve_session_ttl(remember_session)
                session_id = issue_session(ttl_seconds=ttl_seconds)
                secure_cookie = bool(TLS_CERT and TLS_KEY)
                cookie_header = session_cookie_header(
                    session_id,
                    secure=secure_cookie,
                    max_age=int(ttl_seconds) if remember_session else None,
                )
                self._send(
                    200,
                    {
                        "ok": True,
                        "auth": {
                            "viewer": True,
                            "admin": True,
                            "authenticated": True,
                            "token_configured": bool(str(AUTH_TOKEN or "").strip()),
                            "login_url": "/login",
                            "role": "administrator",
                        },
                    },
                    "application/json",
                    {"Set-Cookie": cookie_header},
                )
            else:
                self._send(401, {"error": "invalid dashboard token"}, "application/json")
            return
        if self.path.startswith("/api/") and not authorized:
            if is_admin_route(self.path, "POST"):
                self._send(401, _auth_required_payload(), "application/json")
            else:
                self._send(401, {"error": "dashboard authorization required"}, "application/json")
            return
        if self.path.split("?", 1)[0] == "/api/deployment-history/clear":
            try:
                result = DEPLOYMENT_HISTORY.clear()
                cleared = int(result.get("cleared") or 0)
                remaining = int(result.get("remaining") or 0)
            except Exception as exc:  # noqa: BLE001 - write failure must be explicit
                self._send(500, {"ok": False, "error": str(exc)}, "application/json")
                return
            self._send(
                200,
                {
                    "ok": True,
                    "schema_version": 1,
                    "cleared": cleared,
                    "remaining": remaining,
                    "message": f"Cleared {cleared} deployment history record(s).",
                },
                "application/json",
            )
            return
        if self.path.split("?", 1)[0] == "/api/workers/qualify":
            status_code, payload = mobile_qualification_post_response(data)
            self._send(status_code, payload, "application/json")
            return
        route_path = self.path.split("?", 1)[0]
        if route_path in ("/api/workers/qualification-evidence", "/api/mobile/qualification-evidence"):
            raw_endpoint = data.get("endpoint")
            evidence = data.get("evidence")
            if not isinstance(evidence, Mapping):
                evidence = {
                    key: data.get(key)
                    for key in (
                        "canary",
                        "small_model_canary",
                        "canary_evidence",
                        "latency",
                        "latency_bandwidth",
                        "bandwidth",
                    )
                    if data.get(key) is not None
                }
            try:
                record, ok = mobile_qualification.record_gate_evidence(
                    raw_endpoint, evidence
                )
            except (ValueError, TypeError) as exc:
                self._send(400, {"ok": False, "error": str(exc)}, "application/json")
                return
            _invalidate_state_cache()
            self._send(
                200,
                {
                    "ok": bool(ok),
                    "persisted": bool(ok),
                    "endpoint": mobile_qualification.normalize_endpoint(raw_endpoint),
                    "pending_gate_evidence": record.get("pending_gate_evidence"),
                    "note": (
                        "Raw canary/latency evidence stored; POST /api/workers/qualify "
                        "still probes the endpoint and validates all gates."
                    ),
                },
                "application/json",
            )
            return
        if route_path == "/api/mobile/policy":
            if isinstance(data.get("settings"), Mapping):
                updates = data.get("settings")
            else:
                wrapper_keys = {"ok", "policy", "fingerprint", "effective_policy", "runtime_monitor"}
                updates = {
                    key: value
                    for key, value in data.items()
                    if key not in wrapper_keys
                }
            try:
                settings, ok = mobile_policy.update_policy_settings(updates)
            except (ValueError, TypeError) as exc:
                self._send(400, {"ok": False, "error": str(exc)}, "application/json")
                return
            with _lock:
                _cache["schedule_plan"] = None
            _invalidate_state_cache()
            payload = mobile_policy.settings_api_payload()
            payload.update(
                {
                    "ok": bool(ok),
                    "persisted": bool(ok),
                    "updated": sorted(updates.keys()),
                    "effective_policy": mobile_rpc_policy.policy_metadata(),
                    "runtime_monitor": mobile_runtime.runtime_snapshot(),
                    "fingerprint": mobile_policy.policy_fingerprint(),
                }
            )
            self._send(200, payload, "application/json")
            return
        if route_path in ("/api/workers/mobile-profiles", "/api/mobile/profiles"):
            profile_payload = (
                data.get("profile") if isinstance(data.get("profile"), Mapping) else data
            )
            try:
                profile, ok = mobile_worker_profiles.upsert_profile(profile_payload)
            except (ValueError, TypeError) as exc:
                self._send(400, {"ok": False, "error": str(exc)}, "application/json")
                return
            with _lock:
                _cache["schedule_plan"] = None
            _invalidate_state_cache()
            payload = mobile_worker_profiles.profiles_api_payload()
            payload.update(
                {
                    "ok": bool(ok),
                    "persisted": bool(ok),
                    "profile": profile,
                    "recorded": profile,
                    "effective_policy": mobile_rpc_policy.policy_metadata(),
                }
            )
            self._send(200 if ok else 500, payload, "application/json")
            return
        if self.path.startswith("/api/v1/workers/"):
            self._worker_route(data)
            return
        if self.path == "/api/llama/cancel":
            self._send(200, request_job_cancel(), "application/json")
            return
        if self.path == "/api/benchmark/start":
            try:
                payload = benchmark_start_payload(data)
            except benchmark_runner.BenchmarkJobAlreadyRunningError as exc:
                self._send(
                    409,
                    {"ok": False, "error": str(exc), "job_id": exc.job_id},
                    "application/json",
                )
                return
            except benchmark_runner.PlacementVerificationError as exc:
                self._send(
                    422,
                    {"ok": False, "error": str(exc), "reasons": list(exc.reasons)},
                    "application/json",
                )
                return
            except (TypeError, ValueError) as exc:
                self._send(400, {"ok": False, "error": str(exc)}, "application/json")
                return
            except Exception as exc:  # noqa: BLE001
                self._send(500, {"ok": False, "error": str(exc)}, "application/json")
                return
            self._send(202, payload, "application/json")
            return
        if self.path == "/api/benchmark/cancel":
            snapshot = BENCHMARK_RUNNER.cancel()
            state = str(snapshot.get("state") or "idle")
            self._send(
                200,
                {
                    "ok": True,
                    "cancelled": state == "running" or bool(snapshot.get("cancel_requested")),
                    "state": state,
                    "status": state,
                    "message": (
                        "Benchmark cancellation requested."
                        if state == "running" or snapshot.get("cancel_requested")
                        else "No benchmark job is running."
                    ),
                },
                "application/json",
            )
            return
        if self.path == "/api/layers/rebalance":
            self._with_slot(self._rebalance)
            return

        if self.path == "/api/layers/optimize":
            self._with_slot(lambda: self._optimize_layers(data))
            return
        if self.path == "/api/tailnet/scan":
            self._with_slot(self._scan_tailnet)
            return
        if self.path == "/api/extract":
            self._with_slot(lambda: self._extract(data))
            return
        if self.path == "/api/chat":
            self._with_slot(lambda: self._proxy_chat(data))
            return
        if self.path in ("/api/llama/load", "/api/llama/unload", "/api/llama/download", "/api/models/download"):
            self._llama_route(data)
            return
        if self.path not in ("/api/ollama/start", "/api/ollama/load"):
            self._send(404, {"error": "not found"}, "application/json")
            return
        if not try_acquire_work():
            self._send(429, {"error": "Too many requests in progress."}, "application/json")
            return
        with _lock:
            if _job["running"]:
                release_work()
                self._send(409, {"error": "Something is already running.", "job": dict(_job)}, "application/json")
                return
            action = "start" if self.path.endswith("start") else "load"
            model = data.get("model") or ""
            if not isinstance(model, str) or len(model) > 200:
                release_work()
                self._send(400, {"error": "Choose a model first."}, "application/json")
                return
            CANCEL_LOAD.clear()
            _job.update(
                running=True,
                action=action,
                ok=None,
                message="Working…",
                model=model,
                stage=load_lifecycle.STAGE_QUEUED,
                started_at=time.time(),
                finished_at=None,
                cancel_requested=False,
                cancelled=False,
                hint=None,
                failure=None,
            )

        def _run() -> None:
            try:
                run_job(action, model)
            finally:
                release_work()

        threading.Thread(target=_run, daemon=True).start()
        self._send(202, {"ok": True, "message": "Started."}, "application/json")

    def _mobile_qualification_route(self, data: dict) -> None:
        status_code, payload = mobile_qualification_post_response(data)
        self._send(status_code, payload, "application/json")

    def _worker_route(self, data: dict) -> None:
        """Handle worker lifecycle and telemetry without changing inference membership."""
        path = self.path.split("?", 1)[0]
        parts = path.split("/")
        device_id = urllib.parse.unquote(parts[4]) if len(parts) > 4 else ""
        try:
            if path == "/api/v1/workers/register":
                row = WORKER_REGISTRY.register(data)
                self._send(201, row, "application/json")
                return
            token = str(data.get("registration_token") or "")
            if not device_id:
                self._send(400, {"error": "worker id is required"}, "application/json")
                return
            if path.endswith("/heartbeat"):
                row = WORKER_REGISTRY.heartbeat(
                    device_id,
                    token=token,
                    observed_at=data.get("observed_at"),
                    state=str(data.get("state") or "ready"),
                    metadata=data,
                )
            elif path.endswith("/metrics"):
                row = WORKER_REGISTRY.metrics(
                    device_id,
                    data.get("metrics") or {},
                    token=token,
                    observed_at=data.get("observed_at"),
                    metadata=data,
                )
            elif path.endswith("/rotate-token"):
                row = WORKER_REGISTRY.rotate_token(device_id, token=token)
            elif path.endswith("/unregister"):
                row = WORKER_REGISTRY.unregister(device_id, token=token)
                endpoints = _registry_row_endpoints(row)
                if endpoints:
                    _clear_rpc_probe_failures(endpoints)
                    _scrub_cached_disconnected_worker(endpoints)
                _invalidate_state_cache()
            else:
                self._send(404, {"error": "worker route not found"}, "application/json")
                return
            self._send(200, row, "application/json")
        except PermissionError as exc:
            self._send(401, {"error": str(exc)}, "application/json")
        except KeyError:
            self._send(404, {"error": "worker not found"}, "application/json")
        except (TypeError, ValueError) as exc:
            self._send(400, {"error": str(exc)}, "application/json")

    def _llama_route(self, data: dict) -> None:
        if not try_acquire_work():
            self._send(429, {"error": "Too many requests in progress."}, "application/json")
            return
        path = self.path
        if path in ("/api/llama/download", "/api/models/download"):
            model_id = data.get("model") or ""
            if not isinstance(model_id, str) or not model_id:
                release_work()
                self._send(400, {"error": "Choose a model first."}, "application/json")
                return
            try:
                start_llama_download(model_id)
            except (RuntimeError, ValueError) as exc:
                release_work()
                self._send(409, {"error": str(exc)}, "application/json")
                return
            except Exception:  # noqa: BLE001
                release_work()
                self._send(500, {"error": "Unable to start model download."}, "application/json")
                return
            release_work()
            self._send(202, {"ok": True, "message": "Download started."}, "application/json")
            return
        with _lock:
            if _job["running"]:
                release_work()
                self._send(
                    409,
                    {
                        "error": "Something is already running.",
                        "job": dict(_job),
                        "request_id": _job.get("request_id"),
                    },
                    "application/json",
                )
                return
        request_id = _request_id_from_body(data)
        preview: dict | None = None
        effective_mode: str | None = None
        auto_distribute: bool | None = None
        try:
            if path == "/api/llama/load":
                model, ctx, schedule_mode = llama_load_body(data)
                if ctx < 64 or ctx > 131072:
                    raise ValueError("Context must be between 64 and 131072.")
                profile_name = llama_load_profile(data)
                action = "llama_load"
                with _lock:
                    effective_mode = normalize_schedule_mode(
                        schedule_mode
                        if schedule_mode is not None
                        else _cache.get("schedule_mode")
                    )
                    raw_auto = data.get("auto_distribute")
                    auto_distribute = (
                        _parse_bool_flag(
                            raw_auto,
                            bool(_cache.get("auto_distribute", True)),
                        )
                        if raw_auto is not None
                        else bool(_cache.get("auto_distribute", True))
                    )
                preview = _preview_for_state(
                    current_state(),
                    model,
                    mode=effective_mode,
                    ctx=ctx,
                    auto_distribute=auto_distribute,
                )
                if not preview.get("ok"):
                    capacity = (
                        preview.get("capacity")
                        if isinstance(preview.get("capacity"), Mapping)
                        else {}
                    )
                    error = (
                        preview.get("error")
                        or capacity.get("message")
                        or "Deployment rejected by placement or memory admission."
                    )
                    capacity_message = str(capacity.get("message") or "").strip()
                    if capacity_message and capacity_message not in error:
                        error = f"{error} · {capacity_message}"
                    release_work()
                    self._send(
                        422,
                        {
                            "ok": False,
                            "error": error,
                            "request_id": request_id,
                            "capacity": capacity,
                            "placement_preview": preview,
                        },
                        "application/json",
                    )
                    return
                expected = data.get("expected_preview_fingerprint")
                if expected is not None and not isinstance(expected, str):
                    raise ValueError("expected_preview_fingerprint must be a string.")
                expected = str(expected or "").strip()
                if expected and expected != str(preview.get("fingerprint") or ""):
                    release_work()
                    self._send(
                        409,
                        {
                            "ok": False,
                            "error": "Placement preview is stale; review the refreshed plan and deploy again.",
                            "preview_stale": True,
                            "request_id": request_id,
                            "expected_fingerprint": expected,
                            "current_fingerprint": preview.get("fingerprint"),
                            "capacity": preview.get("capacity"),
                            "placement_preview": preview,
                        },
                        "application/json",
                    )
                    return
            else:
                model, ctx, schedule_mode = "", 2048, None
                profile_name = None
                action = "llama_unload"
        except ValueError as exc:
            release_work()
            self._send(400, {"error": str(exc)}, "application/json")
            return
        except Exception as exc:  # noqa: BLE001
            release_work()
            self._send(500, {"ok": False, "error": str(exc)}, "application/json")
            return
        with _lock:
            CANCEL_LOAD.clear()
            _job.update(
                running=True,
                action=action,
                ok=None,
                message="Working…",
                model=model,
                stage=load_lifecycle.STAGE_QUEUED,
                started_at=time.time(),
                finished_at=None,
                request_id=request_id,
                cancel_requested=False,
                cancelled=False,
                hint=None,
                failure=None,
            )
            if action == "llama_load":
                _cache["schedule_model"] = model
                _cache["schedule_mode"] = effective_mode
                _cache["schedule_ctx"] = ctx
                _cache["auto_distribute"] = auto_distribute
                if isinstance(preview, Mapping) and isinstance(preview.get("plan"), dict):
                    _cache["schedule_plan"] = preview["plan"]
                else:
                    _cache["schedule_plan"] = None
        _history_start(
            request_id,
            model=model or "unload",
            mode=effective_mode,
            ctx=ctx if action == "llama_load" else None,
            fingerprint=(
                preview.get("fingerprint")
                if isinstance(preview, Mapping) and preview.get("fingerprint")
                else None
            ),
        )

        def _run() -> None:
            try:
                run_job(
                    action,
                    model,
                    ctx,
                    schedule_mode=schedule_mode,
                    profile_name=profile_name,
                    request_id=request_id,
                )
            finally:
                release_work()

        threading.Thread(target=_run, daemon=True).start()
        self._send(
            202,
            {
                "ok": True,
                "message": "Started.",
                "request_id": request_id,
                "job": dict(_job),
            },
            "application/json",
        )

    def _scan_tailnet(self) -> None:
        try:
            self._scan_tailnet_body()
        except Exception as exc:  # noqa: BLE001
            self._send(500, {"error": str(exc)}, "application/json")

    def _scan_tailnet_body(self) -> None:
        found = discover_extra_workers()
        with _lock:
            _cache["extra"] = found["added"]
            _cache["scanned_ips"] = [peer["ip"] for peer in found["others"]]
            _cache["endpoints"] = merge_rpc_endpoints(found["added"])
        devices = refresh_rpc(force=True) if found["added"] else []
        message = scan_message(found["others"], found["added"], devices)
        with _lock:
            _cache["scan_message"] = message
        try:
            with _state_lock:
                state = build_state()
                _cache["state"] = state
                _cache["state_at"] = time.time()
        except Exception as exc:  # noqa: BLE001
            self._send(500, {"error": str(exc)}, "application/json")
            return
        self._send(
            200,
            {
                "ok": True,
                "added": [
                    {"name": row["name"], "port": row["port"]}
                    for row in found["added"]
                ],
                "devices": len(devices),
                "message": message,
                "note": state.get("layer_note") or "",
            },
            "application/json",
        )

    def _rebalance(self) -> None:
        devices = refresh_rpc(force=True, scope="core")
        if not devices:
            self._send(502, {"error": "No RPC device answered."}, "application/json")
            return
        try:
            with _state_lock:
                state = build_state(refresh_scope="core")
                _cache["state"] = state
                _cache["state_at"] = time.time()
        except Exception as exc:  # noqa: BLE001
            self._send(500, {"error": str(exc)}, "application/json")
            return
        self._send(
            200,
            {
                "ok": True,
                "devices": len(devices),
                "note": state.get("layer_note") or "",
            },
            "application/json",
        )

    def _optimize_layers_status(self) -> None:
        """Return the cached schedule preview from the latest state."""
        try:
            state = current_state()
            preview = state.get("placement_preview")
            if not isinstance(preview, Mapping) and state.get("schedule_model"):
                preview = _preview_for_state(
                    state,
                    str(state.get("schedule_model") or ""),
                    mode=str(state.get("schedule_mode") or "fastest"),
                    ctx=int(state.get("schedule_ctx") or 2048),
                    auto_distribute=bool(state.get("auto_distribute", True)),
                )
            self._send(
                200,
                _preview_compat_payload(preview, state),
                "application/json",
            )
        except Exception as exc:  # noqa: BLE001
            self._send(500, {"error": str(exc)}, "application/json")

    def _optimize_layers(self, data: dict) -> None:
        """Preview Adaptive Layer Scheduler placement without loading a model."""
        try:
            body = data if isinstance(data, dict) else {}
            raw_model = body.get("model")
            if raw_model is not None and not isinstance(raw_model, str):
                self._send(400, {"error": "model must be a string."}, "application/json")
                return
            with _lock:
                fallback_model = str(_cache.get("schedule_model") or "")
                fallback_mode = str(_cache.get("schedule_mode") or "fastest")
                fallback_ctx = int(_cache.get("schedule_ctx") or 2048)
                fallback_auto = bool(_cache.get("auto_distribute", True))
            model_id, mode, ctx, auto = _preview_request_params(
                body,
                fallback_model=fallback_model,
                fallback_mode=fallback_mode,
                fallback_ctx=fallback_ctx,
                fallback_auto=fallback_auto,
            )
            if not model_id:
                self._send(400, {"error": "Choose a model first."}, "application/json")
                return
            if ctx < 64 or ctx > 131072:
                self._send(
                    400,
                    {"error": "Context must be between 64 and 131072."},
                    "application/json",
                )
                return
            with _lock:
                _cache["schedule_mode"] = mode
                _cache["schedule_model"] = model_id
                _cache["schedule_ctx"] = ctx
                _cache["auto_distribute"] = auto
                _cache["schedule_plan"] = None
            refresh_rpc(force=True, scope="core")
            with _state_lock:
                state = build_state(refresh_scope="core")
                _cache["state"] = state
                _cache["state_at"] = time.time()
                _cache["state_refresh_error"] = None
            preview = state.get("placement_preview")
            if not isinstance(preview, Mapping):
                preview = _preview_for_state(
                    state,
                    model_id,
                    mode=mode,
                    ctx=ctx,
                    auto_distribute=auto,
                )
            plan = preview.get("plan") if isinstance(preview, Mapping) else None
            with _lock:
                if isinstance(plan, dict):
                    _cache["schedule_plan"] = plan
            self._send(
                200,
                _preview_compat_payload(preview, state),
                "application/json",
            )
        except ValueError as exc:
            self._send(400, {"error": str(exc)}, "application/json")
        except Exception as exc:  # noqa: BLE001
            self._send(500, {"error": str(exc)}, "application/json")

    def _extract(self, data: dict) -> None:
        name = data.get("name") or "file"
        raw = data.get("data") or ""
        if not isinstance(name, str) or not name or len(name) > 255:
            self._send(400, {"error": "Attach a file first."}, "application/json")
            return
        if not isinstance(raw, str) or not raw:
            self._send(400, {"error": "Attach a file first."}, "application/json")
            return
        try:
            decoded = base64.b64decode(raw, validate=True)
            text = extract_attachment(name, decoded)
        except Exception as exc:  # noqa: BLE001
            self._send(400, {"error": str(exc)}, "application/json")
            return
        self._send(200, {"text": text}, "application/json")

    def _dated_messages(self, messages: list) -> list:
        today = datetime.now().strftime("%A, %d %B %Y")
        note = (
            f"Today's date is {today}. "
            "A date before today is in the past. A date after today is in the future."
        )
        last_user = -1
        for index, msg in enumerate(messages):
            if isinstance(msg, dict) and msg.get("role") == "user":
                last_user = index
        dated = []
        for index, msg in enumerate(messages):
            if index != last_user or not isinstance(msg, dict):
                dated.append(msg)
                continue
            item = dict(msg)
            item["content"] = note + "\n\n" + str(item.get("content") or "")
            dated.append(item)
        return dated

    def _proxy_chat(self, data: dict) -> None:
        model = data.get("model") or ""
        messages = data.get("messages")
        if not isinstance(model, str) or not model or len(model) > 200:
            self._send(400, {"error": "Choose a loaded model and send a message."}, "application/json")
            return
        try:
            validate_chat_messages(messages)
        except ValueError as exc:
            self._send(400, {"error": str(exc)}, "application/json")
            return
        backend = (data.get("backend") or "").strip().lower()
        use_ollama = backend == "ollama" or data.get("use_ollama") is True
        if use_ollama:
            self._proxy_chat_ollama(model, messages)
            return
        self._proxy_chat_llama(model, messages)

    def _proxy_chat_ollama(self, model: str, messages: list) -> None:
        dated = self._dated_messages(messages)
        payload = json.dumps(
            {
                "model": model,
                "messages": dated,
                "stream": True,
                "keep_alive": "30m",
                "think": False,
            }
        ).encode()
        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            upstream = urllib.request.urlopen(req, timeout=600)
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode(errors="replace")
            try:
                detail = json.loads(raw).get("error", raw)
            except json.JSONDecodeError:
                detail = raw
            if isinstance(detail, dict):
                detail = detail.get("message") or json.dumps(detail)
            context_error = _parse_upstream_context_error(detail)
            if context_error is not None:
                required_tokens, upstream_limit = context_error
                self._send(
                    400,
                    _chat_context_error_payload(
                        model=model,
                        context_limit=upstream_limit,
                        required_tokens=required_tokens,
                        reason="upstream",
                    ),
                    "application/json",
                )
                return
            self._send(exc.code, {"error": detail or f"Ollama returned {exc.code}"}, "application/json")
            return
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            self._send(502, {"error": str(exc)}, "application/json")
            return
        self._stream_upstream(upstream, transform=None)

    def _proxy_chat_llama(self, model: str, messages: list) -> None:
        status = llama_status()
        if not status.get("ready") or not status.get("healthy"):
            dep = status.get("deployment") if isinstance(status.get("deployment"), dict) else {}
            dep_state = str(dep.get("state") or "").upper()
            detail = dep.get("last_error") or "Distributed llama-server is not ready."
            recovery_result = None
            if dep_state in {"DEGRADED", "FAILED"}:
                endpoint = quarantined_worker_endpoint()
                if endpoint:
                    try:
                        recovery_result = recover_worker_loss(
                            failed_endpoint=endpoint,
                            loss_phase=LOSS_MID_GENERATION,
                            conversation_messages=messages,
                        )
                    except Exception as exc:  # noqa: BLE001 - preserve the HTTP error path
                        recovery_result = {"ok": False, "reason": str(exc)}
                        note_inference_failure(detail)
                else:
                    note_inference_failure(detail)
            self._send(
                503,
                {
                    "error": (
                        f"{detail} POST /api/llama/load to redeploy. "
                        "Ollama fallback is disabled for cluster inference."
                    ),
                    "deployment": dep,
                    "recovery": recovery_result,
                },
                "application/json",
            )
            return
        dep = status.get("deployment") if isinstance(status.get("deployment"), dict) else {}
        if str(dep.get("state") or "").upper() == "FAILED" or dep.get("circuit_open"):
            recovery_result = None
            endpoint = quarantined_worker_endpoint()
            if endpoint:
                try:
                    recovery_result = recover_worker_loss(
                        failed_endpoint=endpoint,
                        loss_phase=LOSS_MID_GENERATION,
                        conversation_messages=messages,
                    )
                except Exception as exc:  # noqa: BLE001 - preserve the HTTP error path
                    recovery_result = {"ok": False, "reason": str(exc)}
            self._send(
                503,
                {
                    "error": dep.get("last_error") or "llama deployment circuit open.",
                    "deployment": dep,
                    "restart": status.get("restart"),
                    "recovery": recovery_result,
                },
                "application/json",
            )
            return
        dated = self._dated_messages(messages)
        chat_messages = [
            {"role": msg["role"], "content": msg["content"]}
            for msg in dated
            if isinstance(msg, dict) and msg.get("role") in {"system", "user", "assistant"}
        ]
        info = status.get("model_info") if isinstance(status.get("model_info"), dict) else {}
        served = (
            status.get("model")
            if isinstance(status.get("model"), str) and status.get("model")
            else None
        ) or info.get("name") or info.get("path") or model
        context_limit = _llama_effective_context(status)
        try:
            upstream_messages, _budget = fit_chat_messages_to_context(
                chat_messages,
                context_limit,
                model=str(served or model),
            )
        except ChatContextError as exc:
            self._send(
                400,
                _chat_context_error_payload(
                    model=str(served or model),
                    context_limit=exc.context_limit,
                    required_tokens=exc.required_tokens,
                    reason="preflight",
                    deployment=status.get("deployment"),
                ),
                "application/json",
            )
            return

        def recover_request_failure(
            detail: str,
            partial_text: str = "",
        ) -> dict | None:
            endpoint = quarantined_worker_endpoint()
            if not endpoint:
                note_inference_failure(detail)
                return None
            try:
                return recover_worker_loss(
                    failed_endpoint=endpoint,
                    loss_phase=LOSS_MID_GENERATION,
                    generation_active=True,
                    conversation_messages=chat_messages,
                    partial_assistant_text=partial_text or None,
                )
            except Exception as exc:  # noqa: BLE001 - return a useful failed recovery status
                note_inference_failure(detail)
                return {"ok": False, "reason": str(exc), "failed_endpoint": endpoint}

        payload = json.dumps(
            {
                "model": served,
                "messages": upstream_messages,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
        ).encode()
        req = urllib.request.Request(
            f"{llama_base_url()}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            upstream = urllib.request.urlopen(req, timeout=600)
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode(errors="replace")
            try:
                detail = json.loads(raw).get("error", raw)
                if isinstance(detail, dict):
                    detail = detail.get("message") or json.dumps(detail)
            except json.JSONDecodeError:
                detail = raw
            context_error = _parse_upstream_context_error(detail)
            if context_error is not None:
                required_tokens, upstream_limit = context_error
                self._send(
                    400,
                    _chat_context_error_payload(
                        model=str(served or model),
                        context_limit=upstream_limit or context_limit,
                        required_tokens=required_tokens
                        or estimate_chat_tokens(upstream_messages),
                        reason="upstream",
                        deployment=llama_status().get("deployment"),
                    ),
                    "application/json",
                )
                return
            recovery_result = recover_request_failure(str(detail or exc.code))
            self._send(
                exc.code,
                {
                    "error": detail or f"llama-server returned {exc.code}",
                    "deployment": llama_status().get("deployment"),
                    "recovery": recovery_result,
                },
                "application/json",
            )
            return
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            recovery_result = recover_request_failure(str(exc))
            self._send(
                502,
                {
                    "error": f"llama-server unreachable at {llama_base_url()}: {exc}",
                    "deployment": llama_status().get("deployment"),
                    "recovery": recovery_result,
                },
                "application/json",
            )
            return

        def on_stream_error(detail: str, partial_text: str = "") -> dict | None:
            return recover_request_failure(detail, partial_text)

        self._stream_upstream(
            upstream,
            transform=openai_sse_to_ndjson_lines,
            on_stream_error=on_stream_error,
        )

    def _stream_upstream(self, upstream, transform, on_stream_error=None) -> None:
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        stream_ctx = (
            inference_session()
            if transform is not None and on_stream_error
            else contextlib.nullcontext()
        )
        partial_text: list[str] = []
        try:
            with stream_ctx:
                if transform is None:
                    while True:
                        chunk = upstream.read(4096)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    return

                def chunk_iter():
                    while True:
                        block = upstream.read(4096)
                        if not block:
                            break
                        yield block

                for line in transform(chunk_iter()):
                    try:
                        chunk = json.loads(line.decode("utf-8"))
                        text = (chunk.get("message") or {}).get("content")
                        if isinstance(text, str):
                            partial_text.append(text)
                    except (UnicodeDecodeError, json.JSONDecodeError, AttributeError):
                        pass
                    self.wfile.write(line)
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return
        except OSError as exc:
            if on_stream_error:
                try:
                    recovery = on_stream_error(str(exc), "".join(partial_text))
                except TypeError:
                    recovery = on_stream_error(str(exc))
                if isinstance(recovery, dict):
                    try:
                        payload = json.dumps(
                            {
                                "error": "generation interrupted",
                                "recovery": recovery,
                                "conversation_handoff": recovery.get("conversation_handoff"),
                            }
                        ).encode("utf-8") + b"\n"
                        self.wfile.write(payload)
                        self.wfile.flush()
                    except OSError:
                        pass
        finally:
            try:
                upstream.close()
            except OSError:
                pass


def restore_coordinator_state_on_startup() -> dict:
    """Restore persisted registry/qualifications and drop stale placement."""
    expired_workers: list[dict] = []
    try:
        expired_workers = WORKER_REGISTRY.expire_stale()
    except Exception:  # noqa: BLE001
        expired_workers = []
    applied = apply_persisted_mobile_qualifications()
    cleared_failures = _rpc_probe_failures_snapshot(include_stale=True)
    _clear_cached_worker_failure_entries()
    try:
        status = llama_status()
    except Exception:  # noqa: BLE001
        status = {}
    if not isinstance(status, Mapping) or not status.get("running"):
        try:
            distributed._clear_persisted_coordinator_state()  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass
        _clear_cached_runtime_placement_evidence()
    return {
        "expired_workers": expired_workers,
        "applied_qualifications": applied,
        "cleared_cached_failures": sorted(cleared_failures),
        "worker_registry_path": WORKER_REGISTRY_PATH,
        "qualification_path": str(mobile_qualification.qualification_store_path()),
    }


def main() -> None:
    validate_bind_configuration(HOST, AUTH_TOKEN)
    validate_tls_configuration(HOST, TLS_CERT, TLS_KEY)
    restore_coordinator_state_on_startup()
    try:
        DEPLOYMENT_HISTORY.mark_interrupted()
    except Exception:  # noqa: BLE001 - history cleanup must not block startup
        pass
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    scheme = "http"
    if TLS_CERT and TLS_KEY:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(certfile=TLS_CERT, keyfile=TLS_KEY)
        httpd.socket = context.wrap_socket(httpd.socket, server_side=True)
        scheme = "https"
    print(f"Cluster dashboard at {scheme}://{HOST}:{PORT}", flush=True)
    if AUTOLOAD_MODEL:
        def autoload() -> None:
            time.sleep(max(0.0, AUTOLOAD_DELAY))
            print(f"Autoloading model {AUTOLOAD_MODEL}", flush=True)
            CANCEL_LOAD.clear()
            run_job("llama_load", AUTOLOAD_MODEL, AUTOLOAD_CONTEXT, schedule_mode=AUTOLOAD_MODE)
        threading.Thread(target=autoload, daemon=True, name="compute-kombinat-autoload").start()
    httpd.serve_forever()


apply_persisted_mobile_qualifications()


if __name__ == "__main__":
    main()
