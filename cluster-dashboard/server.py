#!/usr/bin/env python3
"""Local dashboard for the PrivateLM tailnet: machines, memory, and Ollama."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import contextlib
import io
import json
import hmac
from datetime import datetime, timezone
import os
import re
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
    CORE_PROFILE_NAME,
    SERVER_ONLY_PROFILE_NAME,
    get_core_profile,
    get_server_only_profile,
)
from distributed import (  # noqa: E402
    LOAD_FAILURE_OBSERVATION_SOURCE,
    LoadFailureObservation,
    inference_session,
    inference_active_count,
    list_gguf_models,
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
from recovery import LOSS_MID_GENERATION  # noqa: E402
from envfile import env  # noqa: E402
from layer_split import SERVER_HOSTS, schedule_layers  # noqa: E402
from model_profile import profile_gguf  # noqa: E402
import schedule_profiles as adaptive_schedule_profiles  # noqa: E402
from memory_accounting import (  # noqa: E402
    cluster_capacity,
    correct_mobile_device_memory,
    estimate_mobile_available_mib,
)
from transport import normalize_transport  # noqa: E402
from worker_registry import WorkerRegistry  # noqa: E402
from security import authorize_api_request, is_loopback_host, validate_bind_configuration, validate_tls_configuration  # noqa: E402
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
WORKER_REGISTRY_PATH = env("WORKER_REGISTRY_PATH")
WORKER_REGISTRY = WorkerRegistry(WORKER_REGISTRY_PATH or None)
# stories15M-q4_0.gguf. Small enough that every live device can hold it,
# so the shares stay on the power weights until a larger model is selected.
SPLIT_MODEL_MIB = 18.2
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
        30.0, float(env("COMPUTE_KOMBINAT_LOAD_TIMEOUT", "180") or "180")
    )
except (TypeError, ValueError):
    LLAMA_LOAD_TIMEOUT = 180.0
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
SCHEDULE_MODES = ("fastest", "max_capacity", "balanced", "all_workers")


def configured_launch_profile(name: str | None = None):
    """Resolve the explicit inference membership profile from configuration."""
    selected = (name or LAUNCH_PROFILE_NAME or CORE_PROFILE_NAME).strip().lower()
    if selected == CORE_PROFILE_NAME:
        return get_core_profile()
    if selected == SERVER_ONLY_PROFILE_NAME:
        return get_server_only_profile()
    raise ValueError(
        "COMPUTE_KOMBINAT_LAUNCH_PROFILE must be 'core' or 'server-only'."
    )


def profile_refresh_scope(profile) -> str:
    return (
        SERVER_ONLY_PROFILE_NAME
        if getattr(profile, "name", "") == SERVER_ONLY_PROFILE_NAME
        else "core"
    )

_cache = {
    "rpc_at": 0.0,
    "rpc": [],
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
    "auto_distribute": True,
    "schedule_plan": None,
}
_job = {"running": False, "action": "", "ok": None, "message": "", "model": ""}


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
    return subprocess.run(
        args,
        capture_output=True,
        text=True,
        timeout=timeout,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def memory_status() -> tuple[int, int]:
    if os.name != "nt":
        # Linux and other POSIX hosts expose the same values through
        # sysconf. Keep this path dependency-free for the server service.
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
    return {
        "api_schema_version": 2,
        "source_stale": stale,
        "loaded_source_mtime_ns": _LOADED_SOURCE_MTIME_NS,
        "current_source_mtime_ns": current_mtime_ns,
        "started_at": _BACKEND_STARTED_AT,
        "source_error": "; ".join(errors) if errors else None,
        "transport_mode": transport_mode,
        "transport_config_error": transport_config_error,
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
    device from a device that is currently serving RPC.
    """
    peers: list[dict] = []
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
        online = bool(port_open(ip, port)) if probe else False
        peers.append(
            {
                "ip": ip,
                "name": name,
                "os": os_name,
                "status": "LAN RPC online" if online else "LAN peer reachable; RPC unavailable",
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
        # Mobile PrivateLM ports are discovery candidates, not llama.cpp RPC
        # workers. Sending them through --list-devices makes every refresh
        # wait for a long RPC timeout because TCP-open is not an RPC handshake.
        # They enter this list only after a qualified worker registration.
        return ",".join(
            row["endpoint"]
            for row in live
            if row.get("endpoint") and not row.get("mobile")
        )
    return saved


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
            devices.append(
                {
                    "id": match.group(1),
                    "endpoint": match.group(2),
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
            for port in worker_ports():
                host = "127.0.0.1" if peer["name"] == SERVER_NAME and os.name != "nt" else peer["ip"]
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


def _list_rpc_devices(targets: str, *, timeout: float = 25) -> list[dict]:
    """Ask llama-cli for device memory on a comma-separated --rpc list."""
    if not targets:
        return []
    devices: list[dict] = []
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
            devices = parse_rpc_devices(proc.stdout or "")
            if not devices:
                devices = parse_rpc_devices((proc.stderr or "") + "\n" + (proc.stdout or ""))
        except (subprocess.TimeoutExpired, OSError):
            devices = []
    if devices:
        return devices
    if SSH_HOST and LLAMA_CLI:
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
            devices = parse_rpc_devices(proc.stdout or "")
        except (subprocess.TimeoutExpired, OSError):
            devices = []
    return devices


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


def _list_rpc_devices_resilient(targets: str, *, timeout: float = 25) -> list[dict]:
    """List devices even when one dead/malformed RPC peer would abort a joint query.

    llama-cli --list-devices fails the whole call if any endpoint in --rpc is
    unreachable or returns a bad handshake. Probe jointly first, then fall back
    to per-endpoint queries and merge the answers that work.
    """
    endpoints = [part.strip() for part in targets.split(",") if part.strip()]
    # A dead peer can make llama-cli wait for its full process timeout. A
    # short TCP preflight keeps diagnostics bounded while retaining the joint
    # probe whenever every endpoint in the requested set is reachable.
    reachable: list[str] = []
    for endpoint in endpoints:
        hostport = endpoint_host_port(endpoint)
        if hostport and port_open(hostport[0], hostport[1], timeout=min(0.8, timeout)):
            reachable.append(endpoint)
    if len(reachable) != len(endpoints):
        merged: list[dict] = []
        seen: set[str] = set()
        for endpoint in reachable:
            for row in _list_rpc_devices(endpoint, timeout=timeout):
                ep = str(row.get("endpoint") or "")
                rid = str(row.get("id") or "")
                key = f"{ep}|{rid}" if rid else ep
                if not ep or key in seen:
                    continue
                seen.add(key)
                merged.append(row)
        for index, row in enumerate(merged):
            row["id"] = f"RPC{index}"
        return merged

    joint = _list_rpc_devices(targets, timeout=timeout)
    if joint:
        return joint
    if len(endpoints) <= 1:
        return joint
    merged: list[dict] = []
    seen: set[str] = set()
    for endpoint in endpoints:
        hostport = endpoint_host_port(endpoint)
        if hostport and not port_open(hostport[0], hostport[1], timeout=0.8):
            continue
        for row in _list_rpc_devices(endpoint, timeout=timeout):
            ep = str(row.get("endpoint") or "")
            rid = str(row.get("id") or "")
            key = f"{ep}|{rid}" if rid else ep
            if not ep or key in seen:
                continue
            seen.add(key)
            merged.append(row)
    # Re-number globally when falling back to per-host probes (ids may repeat).
    for index, row in enumerate(merged):
        row["id"] = f"RPC{index}"
    return merged


def refresh_rpc(force: bool = False, *, scope: str = "all") -> list[dict]:
    now = time.time()
    with _lock:
        if not force and now - _cache["rpc_at"] < 20 and _cache["rpc"]:
            return list(_cache["rpc"])
    # Ensure the live worker list is current before building --rpc targets.
    if scope in {"core", SERVER_ONLY_PROFILE_NAME}:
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

    devices = _list_rpc_devices_resilient(
        targets,
        timeout=8 if scope in {"core", SERVER_ONLY_PROFILE_NAME} else 25,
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

    with _lock:
        if devices:
            _cache["rpc"] = devices
            _cache["rpc_at"] = time.time()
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
    text = (mode or "").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "fast": "fastest",
        "speed": "fastest",
        "capacity": "max_capacity",
        "max": "max_capacity",
        "balance": "balanced",
        "all": "all_workers",
        "everyone": "all_workers",
    }
    text = aliases.get(text, text)
    return text if text in SCHEDULE_MODES else "fastest"


_RUNTIME_VERSION_CACHE: dict[
    tuple[str, int], tuple[float, str | None, str | None]
] = {}
_RUNTIME_VERSION_CACHE_LOCK = threading.Lock()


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
    error = None
    try:
        with urllib.request.urlopen(f"{url}/version", timeout=1.5) as response:
            payload = json.loads(response.read(4096).decode("utf-8", errors="replace"))
        candidate = payload.get("version") if isinstance(payload, dict) else None
        if isinstance(candidate, str) and candidate.strip():
            version = candidate.strip()
        else:
            error = "Runtime version endpoint returned no version string."
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        error = f"Runtime version probe failed: {exc}"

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


def _schedule_model_profile(model_id: str) -> dict | None:
    """Return measured GGUF placement inputs for the selected model."""
    if not model_id:
        return None
    for row in list_gguf_models():
        if model_id not in {row.get("id"), row.get("filename"), row.get("name"), row.get("path")}:
            continue
        path = row.get("path")
        if not path or not row.get("ready"):
            return None
        profile = profile_gguf(Path(path))
        if profile.get("ok") and profile.get("n_layers") and profile.get("layer_sizes_mib"):
            return profile
        return None
    path = Path(model_id)
    if not path.is_file():
        return None
    profile = profile_gguf(path)
    return profile if profile.get("ok") and profile.get("n_layers") and profile.get("layer_sizes_mib") else None


def _actual_shares_by_endpoint(llama: dict) -> dict[str, dict]:
    """Map endpoint → actual loaded share from llama-server logs when available."""
    if not isinstance(llama, dict):
        return {}
    actual = llama.get("actual") or llama.get("actual_allocation")
    placement = llama.get("placement") if isinstance(llama.get("placement"), dict) else {}
    predicted = list(placement.get("predicted_devices") or placement.get("devices") or [])
    out: dict[str, dict] = {}
    if isinstance(actual, dict) and actual.get("devices"):
        total_layers = sum(int(d.get("layers") or 0) for d in actual["devices"]) or 0
        pred_by_id = {str(d.get("id") or ""): d for d in predicted if d.get("id")}
        for i, device in enumerate(actual["devices"]):
            pred = pred_by_id.get(str(device.get("id") or ""))
            if pred is None and i < len(predicted):
                pred = predicted[i]
            endpoint = (pred or {}).get("endpoint") or device.get("endpoint")
            if not endpoint:
                continue
            layers = device.get("layers")
            share = None
            if layers is not None and total_layers > 0:
                share = float(layers) / float(total_layers)
            elif device.get("share") is not None:
                share = float(device["share"])
            kind = (pred or {}).get("kind") or device.get("kind") or ""
            out[endpoint] = {
                "share": share,
                "split": device.get("split"),
                "layers": layers,
                "kind": kind,
                "name": LAYER_NAMES.get(kind, kind or "device"),
            }
        return out
    # No parsed actual yet — do not treat predicted placement as actual.
    return out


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
                "name": LAYER_NAMES.get(part["kind"], part["kind"]),
                "share": part["share"],
                "layers": part.get("layers"),
                "predicted": True,
            }
            for part in parts
        ]
    actual_parts = []
    actual_total = 0.0
    for part in parts or []:
        actual = (actual_by_endpoint or {}).get(part.get("endpoint") or "")
        if not actual or actual.get("share") is None:
            continue
        share = float(actual["share"])
        actual_total += share
        actual_parts.append(
            {
                "name": actual.get("name") or LAYER_NAMES.get(part.get("kind") or "", part.get("kind") or ""),
                "share": share,
                "layers": actual.get("layers"),
                "predicted": False,
            }
        )
    # Also match by peer endpoints when predicted parts are empty but actual exists
    if not actual_parts and actual_by_endpoint:
        for endpoint, actual in actual_by_endpoint.items():
            host = endpoint.rsplit(":", 1)[0]
            peer_ip = item.get("ip")
            named = LAYER_ENDPOINTS.get(item.get("name") or "", "")
            local_ok = (
                (PC_NAME and item.get("name") == PC_NAME and host in {"127.0.0.1", "localhost"})
                or (SERVER_NAME and item.get("name") == SERVER_NAME and host in {"127.0.0.1", "localhost", SERVER_PROBE_HOST or ""})
            )
            if endpoint == named or host == peer_ip or local_ok:
                if actual.get("share") is None:
                    continue
                share = float(actual["share"])
                actual_total += share
                actual_parts.append(
                    {
                        "name": actual.get("name") or "device",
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


def _devices_for_ip(by_endpoint: dict[str, list[dict]], ip: str) -> list[dict]:
    return [
        dev
        for endpoint, group in by_endpoint.items()
        if endpoint.rsplit(":", 1)[0] == ip
        for dev in group
    ]


def _worker_telemetry_for_peer(peer: dict, rows: list[dict]) -> dict | None:
    """Return the freshest registered worker row matching a configured peer.

    Mobile PrivateLM workers are not llama.cpp RPC endpoints.  Their memory is
    therefore sourced only from the authenticated worker registry, never from
    a TCP-open port or a Tailscale presence bit.  Matching accepts the stable
    configured name and either LAN/Tailscale endpoint host so a DHCP change
    does not make a registered device disappear from the dashboard.
    """
    peer_name = str(peer.get("name") or "").strip().lower()
    hosts = {str(peer.get("ip") or "").strip()}
    for key in ("lan_ip", "tailscale_ip"):
        value = str(peer.get(key) or "").strip()
        if value:
            hosts.add(value)
    matches: list[dict] = []
    for row in rows:
        if not isinstance(row, dict) or row.get("stale"):
            continue
        row_name = str(row.get("name") or row.get("device_id") or "").strip().lower()
        endpoints = row.get("endpoints") if isinstance(row.get("endpoints"), dict) else {}
        endpoint_hosts = set()
        for endpoint in endpoints.values():
            text = str(endpoint or "")
            host = text.rsplit(":", 1)[0] if ":" in text else text
            if host:
                endpoint_hosts.add(host)
        if (peer_name and row_name == peer_name) or hosts.intersection(endpoint_hosts):
            matches.append(row)
    if not matches:
        return None
    matches.sort(key=lambda row: float(row.get("metrics_observed_at") or row.get("last_heartbeat_at") or 0.0), reverse=True)
    return matches[0]


def _telemetry_mib(metrics: dict, mib_key: str, bytes_key: str) -> int | None:
    """Read a non-negative memory metric, accepting MiB or byte payloads."""
    raw = metrics.get(mib_key)
    if raw is None:
        raw = metrics.get(bytes_key)
        if raw is not None:
            try:
                raw = float(raw) / (1024 * 1024)
            except (TypeError, ValueError):
                return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if value < 0 or value != value:
        return None
    return int(round(value))


def build_state(*, refresh_scope: str = "all") -> dict:
    peers = cluster_peers(probe_lan=refresh_scope != "core")
    live = discover_live_workers(scope=refresh_scope)
    # Authenticated worker telemetry is independent from llama.cpp RPC
    # discovery.  Expire missed heartbeats before taking the snapshot so a
    # phone that went offline cannot continue contributing stale RAM.
    WORKER_REGISTRY.expire_stale()
    registered_workers = WORKER_REGISTRY.snapshot()
    local_total, local_free = memory_status()
    srv = server_stats()
    if srv.get("ok"):
        _cache["server"] = srv
    elif _cache.get("server"):
        srv = dict(_cache["server"])
        srv["stale"] = True
    rpc = refresh_rpc(scope=refresh_scope)
    with _lock:
        rpc_observed_at = _cache.get("rpc_at") or 0.0
    pc_probe = endpoint_host_port(PC_ENDPOINT)
    pc_rpc = (
        port_open(*pc_probe) if pc_probe is not None else port_open("127.0.0.1", PC_PROBE_PORT)
    )
    server_rpc = port_open(SERVER_PROBE_HOST, SERVER_PROBE_PORT) if SERVER_PROBE_HOST else False
    ollama = ollama_state()
    gpus = nvidia_gpus()
    by_endpoint: dict[str, list[dict]] = {}
    for dev in rpc:
        by_endpoint.setdefault(dev["endpoint"], []).append(dev)

    with _lock:
        phone_hosts = set(_cache.get("phone_hosts") or set())
        scan_message_text = _cache.get("scan_message") or ""
        schedule_mode = normalize_schedule_mode(_cache.get("schedule_mode"))
        schedule_model = str(_cache.get("schedule_model") or "")
        auto_distribute = bool(_cache.get("auto_distribute", True))
        cached_plan = _cache.get("schedule_plan")
    if PHONE_HOST:
        phone_hosts.add(PHONE_HOST)
    if PHONE_PROBE_HOST:
        phone_hosts.add(PHONE_PROBE_HOST)
    for peer in peers:
        if is_mobile_os(peer.get("os")) or peer["name"] == PHONE_NAME:
            phone_hosts.add(peer["ip"])

    live_by_ip: dict[str, list[dict]] = {}
    live_by_name: dict[str, list[dict]] = {}
    for row in live:
        live_by_ip.setdefault(row["ip"], []).append(row)
        live_by_name.setdefault(row["name"], []).append(row)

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
        hits = live_by_name.get(peer["name"]) or live_by_ip.get(peer["ip"]) or []
        if PC_NAME and peer["name"] == PC_NAME:
            # The dashboard may run on Linux while observing a remote Windows
            # PC over LAN. Never attribute the coordinator's local RAM to that
            # remote row; use the PC RPC pools instead. Windows-hosted
            # dashboards retain the historical local metrics path.
            if os.name == "nt":
                item["ram_total"] = local_total
                item["ram_free"] = local_free
                item["cores"] = os.cpu_count()
                item["gpus"] = gpus
            else:
                apply_extra_memory(item, by_endpoint.get(PC_ENDPOINT, []))
            local_hits = [row for row in hits if row["endpoint"].startswith("127.0.0.1:")]
            item.update(
                local_pc_worker_status(
                    peer["online"],
                    PC_ENDPOINT,
                    pc_rpc,
                    bool(local_hits),
                )
            )
            devs = by_endpoint.get(PC_ENDPOINT, []) or _devices_for_ip(by_endpoint, "127.0.0.1")
            item["devices"] = [
                {
                    "endpoint": d["endpoint"],
                    "total": d["total_mib"] * 1024 * 1024,
                    "free": d["free_mib"] * 1024 * 1024,
                }
                for d in devs
            ]
        elif SERVER_NAME and peer["name"] == SERVER_NAME:
            if srv.get("ok") or srv.get("total"):
                item["ram_total"] = srv["total"]
                item["ram_free"] = srv["free"]
                item["cores"] = srv["cores"]
                item["disk_total"] = srv["disk_total"]
                item["disk_free"] = srv["disk_free"]
            listening = any(":50053" in ln for ln in srv.get("listeners", []))
            item["worker"] = (
                "up"
                if server_rpc or listening or hits or SERVER_ENDPOINT in by_endpoint
                else "down"
            )
            item["gpus"] = srv.get("gpus") or [{
                "name": "GTX 960M",
                "total": None,
                "free": None,
                "note": "Driver is installed, but nvidia-smi did not answer.",
            }]
        elif item["mobile"]:
            telemetry_row = _worker_telemetry_for_peer(peer, registered_workers)
            telemetry = telemetry_row.get("metrics") if telemetry_row else None
            if not isinstance(telemetry, dict):
                telemetry = {}
            item["worker"] = (
                "up"
                if hits or telemetry_row
                else ("down" if peer["online"] else None)
            )
            devs = _devices_for_ip(by_endpoint, peer["ip"])
            if not devs and peer["ip"] == PHONE_PROBE_HOST:
                devs = by_endpoint.get(PHONE_ENDPOINT, [])
            if devs:
                # Prefer corrected RPC free (PrivateLM-style available); fall
                # back to estimating from this peer's OS if raw heap leaked through.
                total_mib = int(devs[0]["total_mib"])
                free_mib = int(devs[0]["free_mib"])
                free_mib = estimate_mobile_available_mib(
                    total_mib, free_mib, peer.get("os")
                )
                item["ram_total"] = total_mib * 1024 * 1024
                item["ram_free"] = free_mib * 1024 * 1024
                if devs[0].get("free_mib_raw") is not None:
                    item["ram_free_raw"] = int(devs[0]["free_mib_raw"]) * 1024 * 1024
                item["memory_source"] = devs[0].get("memory_source") or "rpc_free"
            # A registered mobile agent is the authoritative source when the
            # phone is not a llama.cpp RPC worker.  Do not estimate capacity
            # from the device class or from Tailscale reachability.
            telemetry_total = _telemetry_mib(telemetry, "memory_total_mib", "memory_total_bytes")
            # A worker's allocatable budget is the admission-control value.
            # Keep system-wide MemAvailable as raw diagnostic data only.
            telemetry_available = _telemetry_mib(
                telemetry, "memory_available_mib", "memory_available_bytes"
            )
            telemetry_free = _telemetry_mib(
                telemetry, "memory_allocatable_mib", "memory_allocatable_bytes"
            )
            if telemetry_free is None:
                telemetry_free = telemetry_available
            if telemetry_total is not None:
                item["ram_total"] = telemetry_total * 1024 * 1024
            if telemetry_free is not None:
                item["ram_free"] = telemetry_free * 1024 * 1024
            if telemetry_available is not None:
                item["ram_free_raw"] = telemetry_available * 1024 * 1024
            if telemetry_total is not None or telemetry_free is not None:
                item["memory_source"] = "worker_telemetry"
                if telemetry_row and telemetry_row.get("metrics_observed_at") is not None:
                    item["memory_observed_at"] = telemetry_row["metrics_observed_at"]
            telemetry_vram_total = _telemetry_mib(telemetry, "vram_total_mib", "vram_total_bytes")
            telemetry_vram_free = _telemetry_mib(telemetry, "vram_available_mib", "vram_available_bytes")
            if item["worker"] == "up":
                item["gpus"] = [{
                    "name": phone_gpu_label(peer.get("os")),
                    "total": telemetry_vram_total * 1024 * 1024 if telemetry_vram_total is not None else item["ram_total"],
                    "free": telemetry_vram_free * 1024 * 1024 if telemetry_vram_free is not None else item["ram_free"],
                }]
            else:
                item["gpus"] = []
        else:
            if hits:
                item["worker"] = "up"
            elif peer["online"]:
                item["worker"] = "down"
            extra_devs = _devices_for_ip(by_endpoint, peer["ip"])
            if extra_devs:
                apply_extra_memory(item, extra_devs)
        machines.append(item)

    online_endpoints = _online_worker_endpoints(machines, rpc)
    model_profile = _schedule_model_profile(schedule_model)
    model_mib = _model_size_mib(schedule_model) if model_profile else None
    preview_mib = model_mib or 0.0
    available_for_model_bytes: int | None = None
    excluded_devices: list[dict] = []
    schedule_plan: dict | None = None

    split_by_endpoint: dict[str, list[dict]] = {}
    if online_endpoints and model_profile and model_mib is not None:
        try:
            plan = schedule_layers(
                rpc,
                model_mib=preview_mib,
                n_layers=int(model_profile["n_layers"]),
                layer_sizes_mib=list(model_profile["layer_sizes_mib"]),
                mode=schedule_mode,  # type: ignore[arg-type]
                phone_hosts=phone_hosts,
                online_endpoints=online_endpoints,
                min_devices=1 if len(online_endpoints) < 2 else 2,
            )
            schedule_plan = plan.as_dict()
            excluded_devices = list(plan.excluded)
            if model_mib is not None and plan.ok:
                available_for_model_bytes = int(plan.have_mib * 1024 * 1024)
            if plan.ok:
                for dev in plan.devices:
                    split_by_endpoint.setdefault(dev["endpoint"], []).append(dev)
        except Exception:  # noqa: BLE001
            # Fall back to cached optimize result if live schedule fails.
            if isinstance(cached_plan, dict) and cached_plan.get("model_id") == schedule_model:
                schedule_plan = cached_plan
                excluded_devices = list(cached_plan.get("excluded") or [])
                for dev in cached_plan.get("devices") or []:
                    if not isinstance(dev, dict):
                        continue
                    split_by_endpoint.setdefault(dev["endpoint"], []).append(dev)
                if model_mib is not None and cached_plan.get("ok"):
                    have = cached_plan.get("have_mib")
                    if have is not None:
                        available_for_model_bytes = int(float(have) * 1024 * 1024)
    elif isinstance(cached_plan, dict) and cached_plan.get("model_id") == schedule_model and model_profile:
        schedule_plan = cached_plan
        excluded_devices = list(cached_plan.get("excluded") or [])
        for dev in cached_plan.get("devices") or []:
            if not isinstance(dev, dict):
                continue
            endpoint = dev.get("endpoint")
            if not endpoint or endpoint not in online_endpoints:
                continue
            split_by_endpoint.setdefault(endpoint, []).append(dev)
        if model_mib is not None and cached_plan.get("ok"):
            have = cached_plan.get("have_mib")
            if have is not None:
                available_for_model_bytes = int(float(have) * 1024 * 1024)

    llama = llama_status()

    def candidate_list_devices(endpoint: str) -> list[dict]:
        # A TCP-open mobile PrivateLM port is not a llama.cpp RPC endpoint.
        # Do not spend the full list-devices timeout on discovery-only phones.
        parsed = endpoint_host_port(endpoint)
        if parsed and parsed[0] in phone_hosts:
            return []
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
    actual_by_endpoint = _actual_shares_by_endpoint(llama)
    for item in machines:
        parts = parts_for_peer(item, split_by_endpoint)
        attach_layer_allocation(item, parts, actual_by_endpoint=actual_by_endpoint)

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
    kv_preview = max(32.0, 64.0)  # matches schedule_layers default at ctx=2048
    handshake_failed_eps = {
        str(row["endpoint"])
        for row in workers_status
        if row.get("state") == WATCHDOG_HANDSHAKE_FAILED and row.get("endpoint")
    }
    memory_accounting = cluster_capacity(
        rpc,
        phone_hosts=phone_hosts,
        online_endpoints=online_endpoints,
        configured_endpoints=configured_rpc_endpoints(),
        handshake_failed_endpoints=handshake_failed_eps,
        kv_mib_total=kv_preview,
        model_weight_mib=model_mib if model_mib is not None else preview_mib,
    ).as_dict()
    with _lock:
        job = dict(_job)
        if schedule_plan is not None:
            _cache["schedule_plan"] = schedule_plan
    adaptive_state = adaptive_scheduler_state(schedule_mode, llama)
    return {
        "updated": time.strftime("%H:%M:%S"),
        "memory_observed_at": (
            datetime.fromtimestamp(rpc_observed_at, timezone.utc).isoformat()
            if rpc_observed_at
            else None
        ),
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
        "schedule_mode": schedule_mode,
        "schedule_model": schedule_model,
        "schedule_model_profile": {
            "architecture": model_profile.get("architecture"),
            "n_layers": model_profile.get("n_layers"),
            "weight_mib": model_profile.get("weight_mib"),
        } if model_profile else None,
        "launch_profile": LAUNCH_PROFILE_NAME,
        **adaptive_state,
        "auto_distribute": auto_distribute,
        "excluded_devices": excluded_devices,
        "schedule_plan": schedule_plan,
        "rpc": rpc,
        "workers_status": workers_status,
        "worker_ladder": worker_states.snapshot(),
        "inference_members": worker_states.inference_membership(),
        "worker_ladder_states": list(worker_states.LADDER) + [worker_states.QUARANTINED],
        "ollama": ollama,
        "ollama_bind": listen_addresses(11434),
        "llama": llama,
        "gguf_models": list_gguf_models(),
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
    return result


def current_state() -> dict:
    """Return a cached snapshot and refresh it asynchronously when stale.

    State collection performs network and process probes. Keeping that work out
    of the request thread prevents overlapping browser polls from turning a
    slow worker probe into a slow dashboard. The first request still builds a
    snapshot synchronously so the API has useful data immediately after start.
    """
    def with_live_control_plane(snapshot: dict) -> dict:
        # Worker discovery may be slow, but coordinator/job state must remain
        # fresh for deploy controls and qualification harnesses.
        live = dict(snapshot)
        live["llama"] = llama_status()
        with _lock:
            live["job"] = dict(_job)
        return live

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
        with _lock:
            if (
                _job.get("running")
                and _job.get("action") == "llama_load"
                and _healthy_model_matches_job(str(_job.get("model") or ""))
            ):
                label = _job.get("model")
                _job.update(
                    running=False,
                    ok=True,
                    message=f"{label} is ready at {llama_base_url()}.",
                )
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
        return _state_snapshot(snapshot)

    cached = _cache.get("state")
    age = time.time() - float(_cache.get("state_at") or 0.0)
    if cached and age < STATE_CACHE_TTL:
        snapshot = dict(cached)
        with _lock:
            snapshot["job"] = dict(_job)
        return _state_snapshot(snapshot)
    if cached:
        # A post-load invalidation starts a potentially slow full worker
        # refresh. Keep the API responsive with the last complete snapshot
        # until that background refresh has published its replacement.
        if _state_refreshing:
            snapshot = dict(cached)
            with _lock:
                snapshot["job"] = dict(_job)
            return _state_snapshot(snapshot)
        _schedule_state_refresh()
        snapshot = dict(cached)
        with _lock:
            snapshot["job"] = dict(_job)
        return _state_snapshot(snapshot)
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
    global _state_refreshing
    with _state_refresh_lock:
        if _state_refreshing:
            return
        _state_refreshing = True
        _cache["state_refresh_started_at"] = time.time()
    thread = threading.Thread(target=_refresh_state_background, name="state-refresh", daemon=True)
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


def _refresh_state_background() -> None:
    global _state_refreshing
    try:
        with _state_lock:
            state = build_state()
            _cache["state"] = state
            _cache["state_at"] = time.time()
            _cache["state_refresh_error"] = None
    except Exception as exc:  # noqa: BLE001 - preserve the last complete snapshot
        _cache["state_refresh_error"] = f"{type(exc).__name__}: {exc}"
    finally:
        with _state_refresh_lock:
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


def run_job(action: str, model: str = "", ctx: int = 2048, schedule_mode: str | None = None) -> None:
    _invalidate_state_cache()
    try:
        if action == "start":
            message = start_ollama()
        elif action == "load":
            message = load_model(model)
        elif action == "llama_load":
            with _lock:
                phone_hosts = set(_cache.get("phone_hosts") or set())
                mode = normalize_schedule_mode(schedule_mode or _cache.get("schedule_mode"))
                _cache["schedule_mode"] = mode
                if model:
                    _cache["schedule_model"] = model
            profile = configured_launch_profile()
            refresh_scope = profile_refresh_scope(profile)
            if PHONE_HOST:
                phone_hosts.add(PHONE_HOST)
            # Joint --list-devices (not resilient per-peer) certifies inference
            # membership; refresh_rpc remains diagnostic-only for the UI cache.
            core_rpc_targets = lambda: rpc_targets(scope=refresh_scope)
            core_refresh_rpc = lambda force=False: refresh_rpc(
                force=force, scope=refresh_scope
            )
            message = load_llama_model(
                model,
                ctx,
                rpc_targets=core_rpc_targets,
                refresh_rpc=core_refresh_rpc,
                phone_hosts=phone_hosts,
                schedule_mode=mode,
                joint_list_devices=_list_rpc_devices,
                profile=profile,
                load_failure_observer=observe_load_failure,
                wait_timeout=LLAMA_LOAD_TIMEOUT,
            )
        elif action == "llama_unload":
            message = unload_llama()
        else:
            raise ValueError(action)
        with _lock:
            _job.update(running=False, ok=True, message=message)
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
                    placement_verification="unavailable",
                )
                state["llama"] = live
        _invalidate_state_cache()
        _schedule_post_job_refresh()
    except Exception as exc:  # noqa: BLE001 - surface the failure in the dashboard
        with _lock:
            _job.update(running=False, ok=False, message=str(exc))
        _invalidate_state_cache()
        _schedule_post_job_refresh()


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
        authorized = authorize_api_request(
            HOST, AUTH_TOKEN, headers.get("Authorization"), headers.get("Cookie"),
            getattr(self, "client_address", ("127.0.0.1", 0))[0], TRUSTED_NETWORKS,
        )
        if path.startswith("/api/") and path != "/api/auth/session" and not authorized:
            self._send(401, {"error": "dashboard authorization required"}, "application/json")
            return
        if path == "/login":
            if authorized:
                self.send_response(302)
                self.send_header("Location", "/")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return
            self._send(200, """<!doctype html><meta charset='utf-8'><title>Compute Kombinat login</title>
<style>body{font:16px system-ui;max-width:28rem;margin:15vh auto;background:#10140f;color:#f3e7bd;padding:2rem}input,button{font:inherit;padding:.6rem;margin:.4rem 0;width:100%}button{cursor:pointer}</style>
<h1>Compute Kombinat</h1><p>Enter the dashboard access token.</p><form id='f'><input id='t' type='password' autocomplete='current-password' required><button>Sign in</button></form><p id='e'></p><script>const form=document.getElementById('f'),field=document.getElementById('t'),error=document.getElementById('e');form.addEventListener('submit',async event=>{event.preventDefault();const response=await fetch('/api/auth/session',{method:'POST',credentials:'same-origin',headers:{'Content-Type':'application/json'},body:JSON.stringify({token:field.value.trim()})});if(response.ok)location.href='/';else error.textContent='Access denied';});</script>""", "text/html; charset=utf-8")
            return
        if path == "/api/v1/workers":
            self._send(200, {"schema_version": 1, "workers": WORKER_REGISTRY.snapshot()}, "application/json")
            return
        if path.startswith("/api/v1/workers/"):
            device_id = urllib.parse.unquote(path.rsplit("/", 1)[-1])
            row = next((item for item in WORKER_REGISTRY.snapshot() if item.get("device_id") == device_id), None)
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
        if path == "/api/state":
            try:
                state = dict(current_state())
                state["backend_info"] = backend_info_payload()
                self._send(200, state, "application/json")
            except Exception as exc:  # noqa: BLE001
                self._send(500, {"error": str(exc)}, "application/json")
            return
        if path == "/api/models":
            self._send(200, {
                "schema_version": 1,
                "models": list_gguf_models(),
                "download": llama_status().get("download", {}),
                "models_dir": llama_status().get("models_dir"),
            }, "application/json")
            return
        if path == "/api/layers/optimize":
            # GET returns the latest preview; optional ?model=&mode= refreshes it.
            query = ""
            if "?" in self.path:
                query = self.path.split("?", 1)[1]
            params: dict[str, str] = {}
            for chunk in query.split("&"):
                if not chunk or "=" not in chunk:
                    continue
                key, _, value = chunk.partition("=")
                params[key] = urllib.parse.unquote_plus(value)
            if params.get("model") is not None or params.get("mode") is not None:
                body = {
                    "model": params.get("model"),
                    "mode": params.get("mode"),
                }
                if "auto_distribute" in params:
                    body["auto_distribute"] = params.get("auto_distribute", "").lower() in {
                        "1",
                        "true",
                        "yes",
                    }
                self._optimize_layers(body)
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
        authorized = authorize_api_request(
            HOST, AUTH_TOKEN, headers.get("Authorization"), headers.get("Cookie"),
            client_ip, TRUSTED_NETWORKS,
        )
        if self.path == "/api/auth/session":
            supplied = str(data.get("token") or "").strip()
            if authorized or is_loopback_host(HOST) or (AUTH_TOKEN and hmac.compare_digest(supplied, AUTH_TOKEN)):
                cookie_flags = " HttpOnly; SameSite=Strict; Path=/"
                if TLS_CERT and TLS_KEY:
                    cookie_flags += "; Secure"
                self._send(200, {"ok": True}, "application/json", {"Set-Cookie": f"compute_kombinat_session={AUTH_TOKEN};{cookie_flags}"})
            else:
                self._send(401, {"error": "invalid dashboard token"}, "application/json")
            return
        if self.path.startswith("/api/") and not authorized:
            self._send(401, {"error": "dashboard authorization required"}, "application/json")
            return
        if self.path.startswith("/api/v1/workers/"):
            self._worker_route(data)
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
            _job.update(running=True, action=action, ok=None, message="Working…", model=model)

        def _run() -> None:
            try:
                run_job(action, model)
            finally:
                release_work()

        threading.Thread(target=_run, daemon=True).start()
        self._send(202, {"ok": True, "message": "Started."}, "application/json")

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
                row = WORKER_REGISTRY.heartbeat(device_id, token=token, observed_at=data.get("observed_at"), state=str(data.get("state") or "ready"))
            elif path.endswith("/metrics"):
                row = WORKER_REGISTRY.metrics(device_id, data.get("metrics") or {}, token=token, observed_at=data.get("observed_at"))
            elif path.endswith("/unregister"):
                row = WORKER_REGISTRY.unregister(device_id, token=token)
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
                self._send(409, {"error": "Something is already running.", "job": dict(_job)}, "application/json")
                return
        try:
            if path == "/api/llama/load":
                model, ctx, schedule_mode = llama_load_body(data)
                action = "llama_load"
            else:
                model, ctx, schedule_mode = "", 2048, None
                action = "llama_unload"
        except ValueError as exc:
            release_work()
            self._send(400, {"error": str(exc)}, "application/json")
            return
        with _lock:
            _job.update(running=True, action=action, ok=None, message="Working…", model=model)

        def _run() -> None:
            try:
                run_job(action, model, ctx, schedule_mode=schedule_mode)
            finally:
                release_work()

        threading.Thread(target=_run, daemon=True).start()
        self._send(202, {"ok": True, "message": "Started."}, "application/json")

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
        except Exception as exc:  # noqa: BLE001
            self._send(500, {"error": str(exc)}, "application/json")
            return
        plan = state.get("schedule_plan")
        self._send(
            200,
            {
                "ok": bool(isinstance(plan, dict) and plan.get("ok")),
                "mode": state.get("schedule_mode") or "fastest",
                "model": state.get("schedule_model") or "",
                "plan": plan,
                "excluded_devices": state.get("excluded_devices") or [],
                "memory_total_free_bytes": state.get("memory_total_free_bytes"),
                "memory_online_workers_bytes": state.get("memory_online_workers_bytes"),
                "memory_available_for_model_bytes": state.get("memory_available_for_model_bytes"),
                "layer_note": state.get("layer_note") or "",
                "error": (plan or {}).get("error") if isinstance(plan, dict) else None,
            },
            "application/json",
        )

    def _optimize_layers(self, data: dict) -> None:
        """Preview Adaptive Layer Scheduler placement without loading a model."""
        try:
            body = data if isinstance(data, dict) else {}
            model = body.get("model")
            if model is not None and not isinstance(model, str):
                self._send(400, {"error": "model must be a string."}, "application/json")
                return
            model_id = (model or "").strip() if isinstance(model, str) else ""
            auto = body.get("auto_distribute")
            with _lock:
                if body.get("mode") is not None:
                    _cache["schedule_mode"] = normalize_schedule_mode(str(body.get("mode") or ""))
                if model is not None:
                    _cache["schedule_model"] = model_id
                # Optimize always runs a preview; keep auto-distribute on unless explicitly off.
                if isinstance(auto, bool):
                    _cache["auto_distribute"] = auto
                else:
                    _cache["auto_distribute"] = True
                mode = normalize_schedule_mode(_cache.get("schedule_mode"))
                if not model_id:
                    model_id = str(_cache.get("schedule_model") or "")

            refresh_rpc(force=True, scope="core")
            with _state_lock:
                state = build_state(refresh_scope="core")
                _cache["state"] = state
                _cache["state_at"] = time.time()
            plan = state.get("schedule_plan") if isinstance(state.get("schedule_plan"), dict) else {}
            self._send(
                200,
                {
                    "ok": bool(plan.get("ok")),
                    "mode": mode,
                    "model": model_id,
                    "plan": plan or None,
                    "excluded_devices": state.get("excluded_devices") or [],
                    "memory_total_free_bytes": state.get("memory_total_free_bytes"),
                    "memory_online_workers_bytes": state.get("memory_online_workers_bytes"),
                    "memory_available_for_model_bytes": state.get("memory_available_for_model_bytes"),
                    "layer_note": state.get("layer_note") or "",
                    "error": plan.get("error") or None,
                },
                "application/json",
            )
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

        info = status.get("model_info") if isinstance(status.get("model_info"), dict) else {}
        served = (
            status.get("model")
            if isinstance(status.get("model"), str) and status.get("model")
            else None
        ) or info.get("name") or info.get("path") or model
        payload = json.dumps(
            {
                "model": served,
                "messages": chat_messages,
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


def main() -> None:
    validate_bind_configuration(HOST, AUTH_TOKEN)
    validate_tls_configuration(HOST, TLS_CERT, TLS_KEY)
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
            run_job("llama_load", AUTOLOAD_MODEL, AUTOLOAD_CONTEXT, schedule_mode=AUTOLOAD_MODE)
        threading.Thread(target=autoload, daemon=True, name="compute-kombinat-autoload").start()
    httpd.serve_forever()


if __name__ == "__main__":
    main()
