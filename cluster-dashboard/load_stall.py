#!/usr/bin/env python3
"""Pure load-stall diagnostics: socket sampling and failure classification.

This module contains no live-service assumptions and performs no sleeps or
blocking network I/O.  It provides:

* environment configuration parsing for bounded stalled-load recovery;
* Linux ``/proc/net/tcp`` and ``/proc/net/tcp6`` parsers plus endpoint socket
  matching (including IPv6 and loopback aliases);
* deterministic send-queue trend tracking (``send_queue_stuck``);
* a pure classifier returning a structured stall category and, only when
  observed evidence attributes one endpoint, an exact ``stalled_endpoint``.

Missing or unreadable observations stay ``None``/unavailable; values are never
fabricated.
"""

from __future__ import annotations

import ipaddress
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

SCHEMA_VERSION = 1

DEFAULT_LOAD_INACTIVITY_TIMEOUT_S = 180.0
DEFAULT_STALL_REPLAN_RETRIES = 1
DEFAULT_STALL_RECOVERY_ENABLED = True
DEFAULT_STALL_QUEUE_MIN_SAMPLES = 2
DEFAULT_STALL_QUEUE_MIN_DURATION_S = 0.0
HIGH_SEND_QUEUE_BYTES = 64 * 1024

ENV_LOAD_INACTIVITY_TIMEOUT_S = (
    "COMPUTE_KOMBINAT_LOAD_INACTIVITY_TIMEOUT_S",
    "LOAD_INACTIVITY_TIMEOUT_S",
)
ENV_STALL_REPLAN_RETRIES = (
    "COMPUTE_KOMBINAT_STALL_REPLAN_RETRIES",
    "STALL_REPLAN_RETRIES",
)
ENV_STALL_RECOVERY_ENABLED = (
    "COMPUTE_KOMBINAT_STALL_RECOVERY_ENABLED",
    "STALL_RECOVERY_ENABLED",
)

_TRUTHY = frozenset({"1", "true", "yes", "y", "on", "enable", "enabled", "allow", "allowed"})
_FALSEY = frozenset({"0", "false", "no", "n", "off", "disable", "disabled", "deny", "denied"})

# Classification categories.
CATEGORY_ACTIVE_SLOW_TRANSFER = "active_slow_transfer"
CATEGORY_STALLED_RPC_ENDPOINT = "stalled_rpc_endpoint"
CATEGORY_STALLED_UNATTRIBUTED = "stalled_unattributed"
CATEGORY_MEMORY_PRESSURE = "memory_pressure"
CATEGORY_DISK_IO_BOTTLENECK = "disk_io_bottleneck"
CATEGORY_STALE_DASHBOARD_PROGRESS = "stale_dashboard_progress"
CATEGORY_COORDINATOR_FAILURE = "coordinator_failure"
CATEGORY_TIMEOUT = "timeout"
CATEGORY_CANCELLED = "cancelled"
CATEGORY_IDLE = "idle"
CATEGORY_SUCCEEDED = "succeeded"

# Existing loader/server failure categories are preserved when supplied and no
# stronger observed signal overrides them.
PRESERVED_CATEGORIES = frozenset(
    {
        "timeout",
        "cancelled",
        "worker_connection",
        "model_validation",
        "resources",
        "allocation_plan",
        "buffer_allocation",
        "weight_transfer",
        "context_init",
        "placement_verification",
        "canary",
        "load_failed",
        "admission_rejected",
        "planning_failed",
        "stall_replan_capacity_insufficient",
        "stall_replan_planning_failed",
    }
)

# Categories that must never trigger destructive recovery.
NON_RECOVERY_CATEGORIES = frozenset(
    {
        CATEGORY_ACTIVE_SLOW_TRANSFER,
        CATEGORY_STALE_DASHBOARD_PROGRESS,
        CATEGORY_CANCELLED,
        CATEGORY_IDLE,
        CATEGORY_SUCCEEDED,
    }
)

# Categories that can interrupt an inactive load wait and drive bounded stall
# recovery/cleanup.  ``active_slow_transfer`` and ``stale_dashboard_progress``
# are intentionally absent.
STALL_RECOVERY_CATEGORIES = frozenset(
    {
        CATEGORY_STALLED_RPC_ENDPOINT,
        CATEGORY_STALLED_UNATTRIBUTED,
        CATEGORY_MEMORY_PRESSURE,
        CATEGORY_DISK_IO_BOTTLENECK,
        CATEGORY_COORDINATOR_FAILURE,
    }
)

CATEGORY_LABELS: dict[str, str] = {
    CATEGORY_ACTIVE_SLOW_TRANSFER: "Active load (slow transfer)",
    CATEGORY_STALLED_RPC_ENDPOINT: "Stalled RPC endpoint",
    CATEGORY_STALLED_UNATTRIBUTED: "Stalled load (unattributed endpoint)",
    CATEGORY_MEMORY_PRESSURE: "Memory pressure",
    CATEGORY_DISK_IO_BOTTLENECK: "Disk I/O bottleneck",
    CATEGORY_STALE_DASHBOARD_PROGRESS: "Stale dashboard progress",
    CATEGORY_COORDINATOR_FAILURE: "Coordinator failure",
    CATEGORY_TIMEOUT: "Load timeout",
    CATEGORY_CANCELLED: "Cancelled by operator",
    CATEGORY_IDLE: "No active load",
    CATEGORY_SUCCEEDED: "Load completed",
}

TCP_STATE_NAMES: dict[str, str] = {
    "01": "ESTABLISHED",
    "02": "SYN_SENT",
    "03": "SYN_RECV",
    "04": "FIN_WAIT1",
    "05": "FIN_WAIT2",
    "06": "TIME_WAIT",
    "07": "CLOSE",
    "08": "CLOSE_WAIT",
    "09": "LAST_ACK",
    "0A": "LISTEN",
    "0B": "CLOSING",
    "0C": "NEW_SYN_RECV",
}

ABNORMAL_CONNECTION_STATES = frozenset(
    {
        "CLOSE",
        "CLOSED",
        "CLOSE_WAIT",
        "SYN_SENT",
        "SYN_RECV",
        "NEW_SYN_RECV",
        "FIN_WAIT1",
        "FIN_WAIT2",
        "TIME_WAIT",
        "LAST_ACK",
        "CLOSING",
        "DISCONNECTED",
        "CONNECTION_REFUSED",
        "REFUSED",
        "UNREACHABLE",
        "ERROR",
    }
)
ABSENT_CONNECTION_STATES = frozenset(
    {"ABSENT", "NO_SOCKET", "NO_MATCHING_SOCKET", "MISSING", "NOT_FOUND"}
)
UNREACHABLE_PROBE_STATES = frozenset(
    {
        "unreachable",
        "offline",
        "failed",
        "down",
        "connection_refused",
        "refused",
        "timeout",
        "timed_out",
        "error",
    }
)
COORDINATOR_FAILURE_STATES = frozenset(
    {
        "exited",
        "dead",
        "failed",
        "stopped",
        "missing",
        "unreachable",
        "crashed",
        "terminated",
        "exited_before_ready",
    }
)

_MEMORY_TEXT_RE = re.compile(
    r"(?:lmkd|low memory killer|\boom\b|out of memory|out-of-memory|"
    r"failed to allocate|failed to alloc\b|alloc_buffer[^\n]*\bfail|"
    r"unable to allocate|cannot allocate|allocation failed|"
    r"not enough memory|insufficient memory|buffer allocation failed|"
    r"memory pressure|memory exhausted|killed process[^\n]*memory)",
    re.IGNORECASE,
)
_ALLOCATION_ERROR_RE = re.compile(
    r"(?:failed to allocate|failed to alloc\b|alloc_buffer[^\n]*\bfail|"
    r"unable to allocate|cannot allocate|out of memory|\boom\b|"
    r"allocation failed|not enough memory|insufficient memory|"
    r"buffer allocation failed|failed to create[^\n]*\bbuffer\b)",
    re.IGNORECASE,
)
_ENDPOINT_ERROR_RE = re.compile(
    r"(?:connection refused|unreachable|timed out|timeout|reset by peer|"
    r"broken pipe|handshake failed|socket closed|connection closed|"
    r"network is unreachable|no route to host|failed to connect|"
    r"rpc[^\n]*fail)",
    re.IGNORECASE,
)
_ENDPOINT_IN_TEXT_RE = re.compile(
    r"(?:RPC\d+\s*[\[(])?\s*((?:\[[0-9A-Fa-f:.]+\]|[A-Za-z0-9_.-]+):\d{1,5})",
    re.IGNORECASE,
)

_FALLBACK_ENV_LOADED = False


def _load_env_file_once() -> None:
    """Best-effort compatibility with cluster-dashboard/.env (no side effects)."""
    global _FALLBACK_ENV_LOADED
    if _FALLBACK_ENV_LOADED:
        return
    _FALLBACK_ENV_LOADED = True
    try:
        import envfile

        envfile.load_env()
    except Exception:  # noqa: BLE001 - configuration parsing must not fail
        return


def _env_source(environ: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if environ is not None:
        return environ
    _load_env_file_once()
    return os.environ


def _parse_positive_finite(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            number = float(text)
        except ValueError:
            return None
    else:
        return None
    if not math.isfinite(number) or number <= 0:
        return None
    return number


def _parse_nonneg_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer() and value >= 0:
            return int(value)
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            parsed = int(text, 10)
        except ValueError:
            return None
        return parsed if parsed >= 0 else None
    return None


def _parse_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in _TRUTHY:
            return True
        if text in _FALSEY:
            return False
    return None


def _first_env(environ: Mapping[str, Any], keys: Iterable[str], parser: Callable[[Any], Any], default: Any) -> Any:
    for key in keys:
        if key not in environ:
            continue
        raw = environ.get(key)
        if raw is None:
            continue
        if isinstance(raw, str) and not raw.strip():
            continue
        parsed = parser(raw)
        if parsed is not None:
            return parsed
    return default


def load_inactivity_timeout_s(environ: Mapping[str, Any] | None = None) -> float:
    """Configured inactivity timeout (positive finite seconds; invalid ignored)."""
    source = _env_source(environ)
    return float(
        _first_env(
            source,
            ENV_LOAD_INACTIVITY_TIMEOUT_S,
            _parse_positive_finite,
            DEFAULT_LOAD_INACTIVITY_TIMEOUT_S,
        )
    )


def stall_replan_retries(environ: Mapping[str, Any] | None = None) -> int:
    """Bounded number of automatic stall replans per load (default 1)."""
    source = _env_source(environ)
    return int(
        _first_env(
            source,
            ENV_STALL_REPLAN_RETRIES,
            _parse_nonneg_int,
            DEFAULT_STALL_REPLAN_RETRIES,
        )
    )


def stall_recovery_enabled(environ: Mapping[str, Any] | None = None) -> bool:
    """Whether automatic stalled-load recovery is enabled (default True)."""
    source = _env_source(environ)
    return bool(
        _first_env(
            source,
            ENV_STALL_RECOVERY_ENABLED,
            _parse_bool,
            DEFAULT_STALL_RECOVERY_ENABLED,
        )
    )


def load_stall_config(environ: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "load_inactivity_timeout_s": load_inactivity_timeout_s(environ),
        "stall_replan_retries": stall_replan_retries(environ),
        "stall_recovery_enabled": stall_recovery_enabled(environ),
    }


def _json_safe(value: Any, *, _depth: int = 0) -> Any:
    if _depth > 10:
        return str(value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, Mapping):
        return {
            str(key): _json_safe(item, _depth=_depth + 1)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item, _depth=_depth + 1) for item in value]
    return str(value)


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            return None
    else:
        return None
    return number if math.isfinite(number) else None


def _nonneg_number(value: Any) -> float | None:
    number = _finite_number(value)
    if number is None or number < 0:
        return None
    return number


def _int_value(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer():
            return int(value)
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return int(text, 10)
        except ValueError:
            return None
    return None


# ---------------------------------------------------------------------------
# Configuration info
# ---------------------------------------------------------------------------


def split_endpoint(endpoint: Any) -> tuple[str, int] | None:
    """Return ``(host, port)`` for host:port / [ipv6]:port endpoints."""
    raw = str(endpoint or "").strip()
    if not raw:
        return None
    if raw.startswith("["):
        host, sep, rest = raw[1:].partition("]")
        if not sep or not rest.startswith(":"):
            return None
        port_text = rest[1:]
    else:
        host, sep, port_text = raw.rpartition(":")
        if not sep:
            return None
    if not port_text.isdigit():
        return None
    port = int(port_text)
    if port <= 0 or port > 65535:
        return None
    host = host.strip().strip("[]").lower()
    if host == "localhost":
        host = "127.0.0.1"
    if not host:
        return None
    return host, port


def normalize_endpoint(endpoint: Any) -> str:
    parsed = split_endpoint(endpoint)
    if parsed is None:
        return str(endpoint or "").strip().lower()
    host, port = parsed
    if ":" in host:
        return f"[{host}]:{port}"
    return f"{host}:{port}"


def endpoint_identity(endpoint: Any) -> str:
    host, port = split_endpoint(endpoint) or ("", 0)
    # Treat loopback aliases as one identity for evidence ranking; callers still
    # receive the original endpoint string in ``stalled_endpoint``.
    if host and _host_is_loopback(host):
        return f"loopback:{port}"
    if host.startswith("::ffff:"):
        host = host[7:]
    return f"{host}:{port}"


# ---------------------------------------------------------------------------
# Linux /proc/net/tcp and /proc/net/tcp6 parsing
# ---------------------------------------------------------------------------


def _decode_proc_address(hex_addr: str, *, ipv6: bool) -> str | None:
    text = str(hex_addr or "").strip()
    try:
        if ipv6:
            if len(text) != 32:
                return None
            raw = bytes.fromhex(text)
            if len(raw) != 16:
                return None
            # Linux stores each 32-bit word in host byte order.
            words = [raw[index : index + 4][::-1] for index in range(0, 16, 4)]
            address = ipaddress.IPv6Address(b"".join(words))
            if address.ipv4_mapped is not None:
                return f"::ffff:{address.ipv4_mapped}"
            return str(address)
        if len(text) != 8:
            return None
        raw = bytes.fromhex(text)
        if len(raw) != 4:
            return None
        return str(ipaddress.IPv4Address(raw[::-1]))
    except (ValueError, ipaddress.AddressValueError):
        return None


def _decode_proc_port(hex_port: str) -> int | None:
    text = str(hex_port or "").strip()
    if not text or len(text) > 4:
        return None
    try:
        port = int(text, 16)
    except ValueError:
        return None
    if port < 0 or port > 65535:
        return None
    return port


def _parse_proc_net_row(line: Any, *, ipv6: bool) -> dict[str, Any] | None:
    if not isinstance(line, str):
        line = str(line or "")
    text = line.strip()
    if not text:
        return None
    parts = text.split()
    if len(parts) < 5:
        return None
    if parts[0].lower().rstrip(":") in {"sl", "local_address"}:
        return None
    try:
        int(parts[0].rstrip(":"), 10)
    except ValueError:
        return None
    local_hex, sep, local_port_hex = parts[1].rpartition(":")
    remote_hex, rsep, remote_port_hex = parts[2].rpartition(":")
    if not sep or not rsep:
        return None
    local_address = _decode_proc_address(local_hex, ipv6=ipv6)
    remote_address = _decode_proc_address(remote_hex, ipv6=ipv6)
    local_port = _decode_proc_port(local_port_hex)
    remote_port = _decode_proc_port(remote_port_hex)
    if (
        local_address is None
        or remote_address is None
        or local_port is None
        or remote_port is None
    ):
        return None
    state_code = str(parts[3] or "").strip().upper()
    if len(state_code) != 2:
        return None
    try:
        int(state_code, 16)
    except ValueError:
        return None
    queue_parts = str(parts[4] or "").split(":")
    if len(queue_parts) < 2:
        return None
    try:
        tx_queue = int(queue_parts[0], 16)
        rx_queue = int(queue_parts[1], 16)
    except ValueError:
        return None
    if tx_queue < 0 or rx_queue < 0:
        return None
    inode: int | None = None
    if len(parts) > 9:
        try:
            inode = int(parts[9], 10)
        except ValueError:
            inode = None
    uid: int | None = None
    if len(parts) > 7:
        try:
            uid = int(parts[7], 10)
        except ValueError:
            uid = None
    return {
        "local_address": local_address,
        "local_port": local_port,
        "remote_address": remote_address,
        "remote_port": remote_port,
        "state_code": state_code,
        "state": TCP_STATE_NAMES.get(state_code, "UNKNOWN"),
        "tx_queue_bytes": tx_queue,
        "rx_queue_bytes": rx_queue,
        "send_queue_bytes": tx_queue,
        "recv_queue_bytes": rx_queue,
        "uid": uid,
        "inode": inode,
    }


def parse_proc_net_tcp(text: Any) -> list[dict[str, Any]]:
    """Parse Linux ``/proc/net/tcp`` rows (IPv4, hex queues/ports)."""
    rows: list[dict[str, Any]] = []
    if text is None:
        return rows
    if isinstance(text, (bytes, bytearray)):
        text = bytes(text).decode("utf-8", errors="replace")
    for raw in str(text).splitlines():
        row = _parse_proc_net_row(raw, ipv6=False)
        if row is not None:
            rows.append(row)
    return rows


def parse_proc_net_tcp6(text: Any) -> list[dict[str, Any]]:
    """Parse Linux ``/proc/net/tcp6`` rows (IPv6, hex queues/ports)."""
    rows: list[dict[str, Any]] = []
    if text is None:
        return rows
    if isinstance(text, (bytes, bytearray)):
        text = bytes(text).decode("utf-8", errors="replace")
    for raw in str(text).splitlines():
        row = _parse_proc_net_row(raw, ipv6=True)
        if row is not None:
            rows.append(row)
    return rows


def parse_proc_net_sockets(text: Any, *, ipv6: bool = False) -> list[dict[str, Any]]:
    return parse_proc_net_tcp6(text) if ipv6 else parse_proc_net_tcp(text)


def _read_proc_file(path: Path) -> tuple[str | None, str | None]:
    try:
        return path.read_text(encoding="utf-8", errors="replace"), None
    except PermissionError as exc:
        return None, f"permission_denied: {exc.strerror or exc}"[:200]
    except FileNotFoundError:
        return None, "not_found"
    except OSError as exc:
        return None, f"os_error: {exc.strerror or exc}"[:200]


def sample_proc_net_sockets(
    proc_root: str | Path = "/proc",
    *,
    platform: str | None = None,
    tcp4_reader: Callable[[], Any] | None = None,
    tcp6_reader: Callable[[], Any] | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Read local TCP sockets from ``/proc/net/tcp`` and ``tcp6``.

    Unsupported platforms, permission errors and missing files return
    ``available=False`` with null/empty socket data.  Readers are injectable
    for tests and never require a live ``/proc``.
    """
    kind = str(platform if platform is not None else sys.platform or "").strip().lower()
    is_linux = kind.startswith("linux")
    sockets: list[dict[str, Any]] = []
    sources: dict[str, dict[str, Any]] = {}
    errors: list[str] = []

    if is_linux or tcp4_reader is not None or tcp6_reader is not None:
        raw4: str | None = None
        raw6: str | None = None
        if tcp4_reader is not None:
            try:
                value = tcp4_reader()
                if isinstance(value, (bytes, bytearray)):
                    value = bytes(value).decode("utf-8", errors="replace")
                raw4 = "" if value is None else str(value)
                sources["tcp4"] = {"available": True, "error": None}
            except Exception as exc:  # noqa: BLE001 - probe failure is data
                error = f"{type(exc).__name__}: {exc}"[:200]
                sources["tcp4"] = {"available": False, "error": error}
                errors.append(f"tcp4: {error}")
        elif is_linux:
            root = Path(proc_root) if proc_root is not None else Path("/proc")
            raw4, error4 = _read_proc_file(root / "net" / "tcp")
            sources["tcp4"] = {"available": raw4 is not None, "error": error4}
            if error4:
                errors.append(f"tcp4: {error4}")
        if tcp6_reader is not None:
            try:
                value = tcp6_reader()
                if isinstance(value, (bytes, bytearray)):
                    value = bytes(value).decode("utf-8", errors="replace")
                raw6 = "" if value is None else str(value)
                sources["tcp6"] = {"available": True, "error": None}
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"[:200]
                sources["tcp6"] = {"available": False, "error": error}
                errors.append(f"tcp6: {error}")
        elif is_linux:
            root = Path(proc_root) if proc_root is not None else Path("/proc")
            raw6, error6 = _read_proc_file(root / "net" / "tcp6")
            sources["tcp6"] = {"available": raw6 is not None, "error": error6}
            if error6:
                errors.append(f"tcp6: {error6}")
        if raw4 is not None:
            sockets.extend(parse_proc_net_tcp(raw4))
        if raw6 is not None:
            sockets.extend(parse_proc_net_tcp6(raw6))
        available = any(bool(item.get("available")) for item in sources.values())
        result: dict[str, Any] = {
            "available": available,
            "sockets": sockets,
            "sources": sources,
            "errors": errors,
            "error": None if available else (errors[-1] if errors else "unavailable"),
            "source": "proc_net_tcp"
            if (tcp4_reader is None and tcp6_reader is None)
            else "injected_reader",
        }
    else:
        result = {
            "available": False,
            "sockets": [],
            "sources": {},
            "errors": [],
            "error": "unsupported_platform",
            "source": "proc_net_tcp",
        }
    if now is not None:
        result["observed_at"] = float(now)
    return result


def _host_is_loopback(host: str) -> bool:
    text = str(host or "").strip().strip("[]").lower()
    if text == "localhost":
        return True
    try:
        return ipaddress.ip_address(text).is_loopback
    except ValueError:
        return False


def _unmap_host(host: str) -> str:
    text = str(host or "").strip().strip("[]").lower()
    if text.startswith("::ffff:"):
        return text[7:]
    return text


def _hosts_match(socket_host: Any, endpoint_host: Any) -> bool:
    a = _unmap_host(str(socket_host or ""))
    b = _unmap_host(str(endpoint_host or ""))
    if not a or not b:
        return False
    if a == b:
        return True
    if _host_is_loopback(a) and _host_is_loopback(b):
        return True
    try:
        return ipaddress.ip_address(a) == ipaddress.ip_address(b)
    except ValueError:
        return False


def match_endpoint_socket(
    endpoint: Any,
    sockets: Iterable[Mapping[str, Any]] | None,
) -> dict[str, Any] | None:
    """Return the best deterministic local TCP socket matching ``endpoint``."""
    parsed = split_endpoint(endpoint)
    if parsed is None or not sockets:
        return None
    host, port = parsed
    matches: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    for socket_row in sockets:
        if not isinstance(socket_row, Mapping):
            continue
        remote_port = _int_value(socket_row.get("remote_port"))
        if remote_port != port:
            continue
        remote_host = str(socket_row.get("remote_address") or "")
        if not _hosts_match(remote_host, host):
            continue
        state = str(socket_row.get("state") or "").upper()
        state_priority = 0 if state == "ESTABLISHED" else (1 if state in ABNORMAL_CONNECTION_STATES else 2)
        local_port = _int_value(socket_row.get("local_port")) or 0
        inode = _int_value(socket_row.get("inode"))
        sort_key = (
            state_priority,
            state,
            str(socket_row.get("local_address") or ""),
            local_port,
            str(remote_host),
            remote_port,
            inode if inode is not None else 0,
        )
        matches.append((sort_key, dict(socket_row)))
    if not matches:
        return None
    matches.sort(key=lambda item: item[0])
    return matches[0][1]


def observe_endpoint_socket(
    endpoint: Any,
    sample: Any,
    *,
    now: float | None = None,
) -> dict[str, Any]:
    """Map a socket sample onto one configured endpoint without inventing data."""
    at = float(now) if now is not None else None
    available = False
    sockets: list[Mapping[str, Any]] = []
    error: str | None = None
    if isinstance(sample, Mapping) and "sockets" in sample:
        sockets_value = sample.get("sockets")
        if isinstance(sockets_value, (list, tuple)):
            sockets = [row for row in sockets_value if isinstance(row, Mapping)]
        available_value = sample.get("available")
        if isinstance(available_value, bool):
            available = available_value
        else:
            available = True
        if sample.get("error") is not None:
            error = str(sample.get("error"))[:200]
    elif isinstance(sample, (list, tuple)):
        sockets = [row for row in sample if isinstance(row, Mapping)]
        available = True
    elif isinstance(sample, Mapping) and (
        "remote_address" in sample or "state" in sample
    ):
        sockets = [sample]
        available = True
    elif sample is None:
        available = False
        error = "unavailable"
    else:
        available = False
        error = f"invalid socket sample: {type(sample).__name__}"

    base: dict[str, Any] = {
        "endpoint": str(endpoint),
        "connection_state": "unavailable",
        "send_queue_bytes": None,
        "recv_queue_bytes": None,
        "tx_queue_bytes": None,
        "rx_queue_bytes": None,
        "socket_observed": False,
        "socket_observation_available": bool(available),
        "socket_observed_at": at,
        "local_address": None,
        "local_port": None,
        "remote_address": None,
        "remote_port": None,
        "state_code": None,
        "inode": None,
        "socket_error": error,
    }
    if not available:
        return base
    matched = match_endpoint_socket(endpoint, sockets)
    if matched is None:
        base["connection_state"] = "absent"
        base["socket_error"] = None
        return base
    tx = _int_value(matched.get("send_queue_bytes", matched.get("tx_queue_bytes")))
    rx = _int_value(matched.get("recv_queue_bytes", matched.get("rx_queue_bytes")))
    if tx is not None and tx < 0:
        tx = None
    if rx is not None and rx < 0:
        rx = None
    base.update(
        {
            "connection_state": str(matched.get("state") or "UNKNOWN").upper(),
            "send_queue_bytes": tx,
            "recv_queue_bytes": rx,
            "tx_queue_bytes": tx,
            "rx_queue_bytes": rx,
            "socket_observed": True,
            "socket_error": None,
            "local_address": matched.get("local_address"),
            "local_port": matched.get("local_port"),
            "remote_address": matched.get("remote_address"),
            "remote_port": matched.get("remote_port"),
            "state_code": matched.get("state_code"),
            "inode": matched.get("inode"),
        }
    )
    return base


def evaluate_send_queue_stuck(
    history: Iterable[Mapping[str, Any]] | None,
    *,
    now: float | None = None,
    min_samples: int = DEFAULT_STALL_QUEUE_MIN_SAMPLES,
    min_duration_s: float = DEFAULT_STALL_QUEUE_MIN_DURATION_S,
) -> dict[str, Any]:
    """Pure send-queue trend evaluation from ordered observations.

    ``send_queue_stuck`` is True only after repeated observed non-draining
    non-zero queue samples (no decrease, duration >= threshold).  It is False
    for observed empty/draining/insufficient samples and None when queue
    observations are unavailable.
    """
    rows = [dict(item) for item in (history or []) if isinstance(item, Mapping)]
    min_count = max(1, int(min_samples or 1))
    duration_threshold = max(0.0, float(min_duration_s or 0.0))

    # Unavailable/missing current socket observation must not inherit stale
    # historical queue state.
    if rows:
        latest_row = rows[-1]
        if latest_row.get("socket_observed") is False or (
            latest_row.get("socket_observation_available") is False
            and latest_row.get("socket_observed") is not True
        ):
            return {
                "stuck": None,
                "reason": "send queue unavailable",
                "trend": "unavailable",
                "samples": 0,
                "observed_for_s": None,
                "delta_bytes": None,
                "observed_since": None,
            }

    observed: list[dict[str, Any]] = []
    for row in rows:
        matched = row.get("socket_observed")
        available = row.get("socket_observation_available")
        tx_raw = row.get("send_queue_bytes")
        if tx_raw is None and "tx_queue_bytes" in row:
            tx_raw = row.get("tx_queue_bytes")
        tx = _int_value(tx_raw)
        if matched is False:
            continue
        if matched is None and available is False:
            continue
        if tx is None or tx < 0:
            continue
        observed.append(
            {
                "at": _finite_number(row.get("at", row.get("observed_at"))),
                "send_queue_bytes": tx,
                "connection_state": str(row.get("connection_state") or "").upper() or None,
            }
        )

    if not observed:
        return {
            "stuck": None,
            "reason": "send queue unavailable",
            "trend": "unavailable",
            "samples": 0,
            "observed_for_s": None,
            "delta_bytes": None,
            "observed_since": None,
        }

    latest = observed[-1]
    latest_tx = int(latest["send_queue_bytes"])
    if latest_tx == 0:
        return {
            "stuck": False,
            "reason": "send queue empty",
            "trend": "empty",
            "samples": len(observed),
            "observed_for_s": 0.0,
            "delta_bytes": 0,
            "observed_since": latest.get("at"),
        }

    previous_tx = (
        int(observed[-2]["send_queue_bytes"]) if len(observed) >= 2 else None
    )
    delta = latest_tx - previous_tx if previous_tx is not None else None
    if previous_tx is not None and latest_tx < previous_tx:
        return {
            "stuck": False,
            "reason": (
                f"send queue draining: {previous_tx} -> {latest_tx} bytes"
            ),
            "trend": "draining",
            "samples": len(observed),
            "observed_for_s": _duration_between(observed, latest),
            "delta_bytes": delta,
            "observed_since": observed[-1].get("at"),
        }

    # Walk backward through consecutive non-zero samples with non-decreasing
    # queue bytes (a decrease means draining/reset).
    run: list[dict[str, Any]] = [observed[-1]]
    for index in range(len(observed) - 2, -1, -1):
        current = observed[index]
        nxt = run[0]
        if current["send_queue_bytes"] <= 0:
            break
        if nxt["send_queue_bytes"] < current["send_queue_bytes"]:
            # Queue drained between earlier and later sample.
            break
        run.insert(0, current)

    duration = _duration_between(run, run[-1])
    observed_for = duration if duration is not None else 0.0
    samples = len(run)
    if samples < min_count:
        return {
            "stuck": False,
            "reason": (
                f"send queue non-zero ({latest_tx} bytes) but only {samples} "
                f"observation(s); need {min_count}"
            ),
            "trend": "nonzero" if samples <= 1 else "non_draining",
            "samples": len(observed),
            "observed_for_s": observed_for,
            "delta_bytes": delta,
            "observed_since": run[0].get("at") if run else latest.get("at"),
        }
    if observed_for < duration_threshold:
        return {
            "stuck": False,
            "reason": (
                f"send queue non-draining for {observed_for:.1f}s "
                f"(< {duration_threshold:g}s threshold)"
            ),
            "trend": "non_draining",
            "samples": len(observed),
            "observed_for_s": observed_for,
            "delta_bytes": delta,
            "observed_since": run[0].get("at") if run else latest.get("at"),
        }
    trend = "increasing" if (delta is not None and delta > 0) else "flat"
    return {
        "stuck": True,
        "reason": (
            f"send queue non-draining: {samples} observations, "
            f"{latest_tx} bytes for {observed_for:.1f}s"
        ),
        "trend": trend,
        "samples": len(observed),
        "observed_for_s": observed_for,
        "delta_bytes": delta,
        "observed_since": run[0].get("at") if run else latest.get("at"),
    }


def _duration_between(rows: list[Mapping[str, Any]], latest: Mapping[str, Any]) -> float | None:
    if not rows:
        return None
    end = _finite_number(latest.get("at"))
    start = _finite_number(rows[0].get("at"))
    if end is None or start is None:
        return 0.0
    return round(max(0.0, end - start), 3)


class EndpointSocketTracker:
    """Bounded per-endpoint socket history with explicit stuck detection."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] | None = None,
        max_history: int = 32,
        min_samples: int = DEFAULT_STALL_QUEUE_MIN_SAMPLES,
        min_duration_s: float = DEFAULT_STALL_QUEUE_MIN_DURATION_S,
    ) -> None:
        self._clock = clock
        self._max_history = max(2, int(max_history))
        self._min_samples = max(1, int(min_samples))
        self._min_duration_s = max(0.0, float(min_duration_s or 0.0))
        self._history: dict[str, list[dict[str, Any]]] = {}

    def reset(self, endpoint: str | None = None) -> None:
        if endpoint is None:
            self._history.clear()
            return
        self._history.pop(normalize_endpoint(endpoint), None)

    def history(self, endpoint: str) -> list[dict[str, Any]]:
        return [dict(item) for item in self._history.get(normalize_endpoint(endpoint), [])]

    def observe(
        self,
        endpoint: Any,
        observation: Any,
        *,
        now: float | None = None,
    ) -> dict[str, Any]:
        at = float(
            now
            if now is not None
            else (self._clock() if self._clock is not None else 0.0)
        )
        if isinstance(observation, Mapping) and "socket_observation_available" in observation:
            obs = dict(observation)
        else:
            obs = observe_endpoint_socket(endpoint, observation, now=at)
        obs["observation_at"] = at
        key = normalize_endpoint(endpoint)
        row = {
            "at": at,
            "endpoint": str(endpoint),
            "connection_state": obs.get("connection_state"),
            "send_queue_bytes": obs.get("send_queue_bytes"),
            "recv_queue_bytes": obs.get("recv_queue_bytes"),
            "socket_observed": obs.get("socket_observed"),
            "socket_observation_available": obs.get("socket_observation_available"),
        }
        history = self._history.setdefault(key, [])
        history.append(row)
        if len(history) > self._max_history:
            del history[: len(history) - self._max_history]
        assessment = evaluate_send_queue_stuck(
            history,
            now=at,
            min_samples=self._min_samples,
            min_duration_s=self._min_duration_s,
        )
        previous = history[-2] if len(history) >= 2 else None
        previous_tx = (
            _int_value(previous.get("send_queue_bytes")) if previous else None
        )
        previous_rx = (
            _int_value(previous.get("recv_queue_bytes")) if previous else None
        )
        tx = _int_value(obs.get("send_queue_bytes"))
        rx = _int_value(obs.get("recv_queue_bytes"))
        last_activity_at: float | None = None
        if (
            previous is not None
            and previous.get("socket_observed")
            and obs.get("socket_observed")
        ):
            tx_drained = (
                previous_tx is not None and tx is not None and tx < previous_tx
            )
            rx_advanced = (
                previous_rx is not None and rx is not None and rx > previous_rx
            )
            if tx_drained or rx_advanced:
                last_activity_at = at
        merged = dict(obs)
        merged.update(
            {
                "endpoint": str(endpoint),
                "socket_observed_at": at,
                "send_queue_stuck": assessment["stuck"],
                "send_queue_stuck_reason": assessment["reason"],
                "send_queue_trend": assessment["trend"],
                "send_queue_samples": assessment["samples"],
                "send_queue_observed_for_s": assessment["observed_for_s"],
                "send_queue_observed_since": assessment["observed_since"],
                "send_queue_delta_bytes": assessment["delta_bytes"],
                "send_queue_history": [
                    {
                        "at": item.get("at"),
                        "connection_state": item.get("connection_state"),
                        "send_queue_bytes": item.get("send_queue_bytes"),
                        "recv_queue_bytes": item.get("recv_queue_bytes"),
                        "socket_observed": item.get("socket_observed"),
                    }
                    for item in history[-8:]
                ],
                "send_queue_observation_count": len(history),
                "last_queue_activity_at": last_activity_at,
            }
        )
        return _json_safe(merged)


# ---------------------------------------------------------------------------
# Pure evidence helpers shared with load_progress / classifier
# ---------------------------------------------------------------------------


def extract_endpoint_from_text(
    text: Any,
    endpoints: Iterable[Any] | None = None,
) -> str | None:
    """Find a configured endpoint (or literal host:port) mentioned in text."""
    if text is None:
        return None
    if isinstance(text, (bytes, bytearray)):
        text = bytes(text).decode("utf-8", errors="replace")
    value = str(text)
    if not value:
        return None
    normalized_map: dict[str, str] = {}
    for endpoint in endpoints or ():
        key = normalize_endpoint(endpoint)
        if key:
            normalized_map.setdefault(key, str(endpoint))
    # Prefer exact configured endpoint strings/normalized forms.
    for endpoint in endpoints or ():
        raw = str(endpoint)
        if raw and raw in value:
            return raw
        key = normalize_endpoint(raw)
        if key and key.lower() in value.lower():
            return raw
    for match in _ENDPOINT_IN_TEXT_RE.finditer(value):
        candidate = match.group(1)
        key = normalize_endpoint(candidate)
        if key in normalized_map:
            return normalized_map[key]
        parsed = split_endpoint(candidate)
        if parsed is not None:
            host, port = parsed
            # Only accept literal numeric hosts from logs; hostnames are less
            # reliable and would risk fabricating attribution.
            try:
                ipaddress.ip_address(host)
            except ValueError:
                continue
            return candidate
    return None


def _mapping_triggered(mapping: Any) -> dict[str, Any] | None:
    if not isinstance(mapping, Mapping):
        return None
    observed = mapping.get("observed")
    triggered = mapping.get("triggered")
    alloc = _nonneg_number(
        mapping.get(
            "allocatable_memory_mib",
            mapping.get(
                "allocatable_memory",
                mapping.get("available_mib", mapping.get("available_memory_mib")),
            ),
        )
    )
    threshold = _nonneg_number(
        mapping.get(
            "threshold_mib",
            mapping.get("pressure_threshold_mib", mapping.get("threshold")),
        )
    )
    if triggered is None and alloc is not None and threshold is not None:
        triggered = alloc < threshold
    if triggered is None:
        for key in (
            "oom",
            "oom_killed",
            "out_of_memory",
            "lmkd",
            "allocation_error",
            "memory_exhausted",
            "exceeded",
            "pressure",
            "memory_pressure",
        ):
            if mapping.get(key) is True:
                triggered = True
                break
        signal = str(mapping.get("signal") or mapping.get("kind") or "").lower()
        if triggered is None and signal in {"oom", "lmkd", "allocation_error", "out_of_memory", "memory_pressure"}:
            triggered = True
    signal = str(
        mapping.get("kind")
        or mapping.get("signal")
        or mapping.get("code")
        or mapping.get("reason")
        or ""
    ).lower()
    if triggered is None and signal:
        if any(
            token in signal
            for token in (
                "oom",
                "lmkd",
                "allocation",
                "out of memory",
                "memory pressure",
                "exhausted",
            )
        ):
            triggered = True
        elif mapping.get("observed") is True:
            triggered = False
    if triggered is None:
        return None
    normalized: dict[str, Any] = {
        "observed": True if observed is None else bool(observed),
        "triggered": bool(triggered),
        "source": mapping.get("source"),
        "kind": mapping.get("kind") or mapping.get("signal"),
        "reason": mapping.get("reason"),
        "code": mapping.get("code"),
        "allocatable_memory_mib": alloc,
        "threshold_mib": threshold,
        "endpoint": mapping.get("endpoint"),
        "at": mapping.get("at"),
    }
    if mapping.get("explicit") is not None:
        normalized["explicit"] = bool(mapping.get("explicit"))
    return _json_safe(normalized)


def _compact_text(value: Any, limit: int = 300) -> str | None:
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray)):
        value = bytes(value).decode("utf-8", errors="replace")
    text = str(value).replace("\r", "\n").strip()
    if not text:
        return None
    return text[:limit]


def collect_memory_pressure_signals(
    evidence: Mapping[str, Any],
    *,
    configured_endpoints: Iterable[Any] | None = None,
) -> dict[str, Any] | None:
    """Return observed memory-pressure summary, or None when unobserved."""
    endpoints_snapshot = evidence.get("endpoints")
    endpoint_names: list[str] = []
    endpoint_rows: list[Mapping[str, Any]] = []
    if isinstance(endpoints_snapshot, Mapping):
        for key, value in endpoints_snapshot.items():
            if isinstance(value, Mapping):
                row = dict(value)
                row.setdefault("endpoint", key)
                endpoint_rows.append(row)
                endpoint_names.append(str(row.get("endpoint") or key))
    elif isinstance(endpoints_snapshot, (list, tuple)):
        for item in endpoints_snapshot:
            if not isinstance(item, Mapping):
                continue
            row = dict(item)
            endpoint_rows.append(row)
            if row.get("endpoint"):
                endpoint_names.append(str(row.get("endpoint")))
    names = list(configured_endpoints or []) + endpoint_names
    # Deduplicate preserving order.
    unique_names: list[str] = []
    seen_names: set[str] = set()
    for name in names:
        text = str(name or "").strip()
        if text and text not in seen_names:
            seen_names.add(text)
            unique_names.append(text)

    workers: list[dict[str, Any]] = []
    signals: list[dict[str, Any]] = []
    coordinator_summary: dict[str, Any] | None = None
    observed_any = False
    triggered_any = False

    top_mapping = evidence.get("memory_pressure")
    top = _mapping_triggered(top_mapping)
    if top is not None:
        observed_any = True
        triggered_any = triggered_any or bool(top.get("triggered"))
        top_endpoint = (
            top.get("endpoint")
            or (top_mapping.get("stalled_endpoint") if isinstance(top_mapping, Mapping) else None)
            or (top_mapping.get("endpoint") if isinstance(top_mapping, Mapping) else None)
            or evidence.get("endpoint")
            or evidence.get("stalled_endpoint")
        )
        signals.append(
            {
                "source": "memory_pressure",
                "kind": top.get("kind") or ("memory_pressure" if top.get("triggered") else "observed"),
                "triggered": bool(top.get("triggered")),
                "endpoint": top_endpoint,
                "reason": top.get("reason"),
            }
        )

    for row in endpoint_rows:
        endpoint = str(row.get("endpoint") or "")
        pressure = _mapping_triggered(row.get("memory_pressure"))
        if pressure is None:
            continue
        observed_any = True
        triggered_any = triggered_any or bool(pressure.get("triggered"))
        entry = {
            "endpoint": endpoint,
            "observed": True,
            "triggered": bool(pressure.get("triggered")),
            "allocatable_memory_mib": pressure.get("allocatable_memory_mib"),
            "threshold_mib": pressure.get("threshold_mib"),
            "source": pressure.get("source"),
            "reason": pressure.get("reason"),
        }
        workers.append(entry)
        if pressure.get("triggered"):
            signals.append(
                {
                    "source": "worker_memory_pressure",
                    "kind": pressure.get("kind") or "memory_pressure",
                    "triggered": True,
                    "endpoint": endpoint,
                    "reason": pressure.get("reason")
                    or (
                        f"allocatable memory {pressure.get('allocatable_memory_mib')} MiB "
                        f"below threshold {pressure.get('threshold_mib')} MiB"
                        if pressure.get("allocatable_memory_mib") is not None
                        and pressure.get("threshold_mib") is not None
                        else None
                    ),
                }
            )

    coordinator = evidence.get("coordinator") if isinstance(evidence.get("coordinator"), Mapping) else {}
    coord_pressure = _mapping_triggered(coordinator.get("memory_pressure"))
    if coord_pressure is not None:
        observed_any = True
        triggered_any = triggered_any or bool(coord_pressure.get("triggered"))
        coordinator_summary = coord_pressure
        if coord_pressure.get("triggered"):
            signals.append(
                {
                    "source": "coordinator_memory_pressure",
                    "kind": coord_pressure.get("kind") or "memory_pressure",
                    "triggered": True,
                    "endpoint": coord_pressure.get("endpoint"),
                    "reason": coord_pressure.get("reason"),
                }
            )

    text_candidates: list[tuple[str, Any]] = []
    if evidence.get("error"):
        text_candidates.append(("error", evidence.get("error")))
    if evidence.get("reason"):
        text_candidates.append(("reason", evidence.get("reason")))
    last_event = evidence.get("last_log_event")
    if isinstance(last_event, Mapping) and last_event.get("line"):
        text_candidates.append(("last_log_event", last_event.get("line")))
    for key in ("recent_logs", "logs"):
        rows = evidence.get(key)
        if isinstance(rows, (list, tuple)):
            for line in rows[-50:]:
                if isinstance(line, Mapping):
                    line = line.get("line")
                if line:
                    text_candidates.append((key, line))
    error_kind = str(evidence.get("error_kind") or "").strip().lower()
    allocation_error = error_kind == "allocation"
    for source_name, text in text_candidates:
        compact = _compact_text(text, limit=400)
        if not compact:
            continue
        memory_match = bool(_MEMORY_TEXT_RE.search(compact)) or (
            allocation_error and source_name == "error"
        )
        if not memory_match:
            continue
        endpoint = extract_endpoint_from_text(compact, unique_names)
        triggers = bool(_ALLOCATION_ERROR_RE.search(compact)) or allocation_error or any(
            token in compact.lower() for token in ("oom", "lmkd", "memory pressure", "out of memory")
        )
        if not triggers and source_name not in {"error", "last_log_event"}:
            continue
        if triggers:
            observed_any = True
            triggered_any = True
        signals.append(
            {
                "source": f"log:{source_name}",
                "kind": "allocation_error" if "allocat" in compact.lower() else "memory_pressure",
                "triggered": triggers,
                "endpoint": endpoint,
                "text": compact,
            }
        )

    if not observed_any and not signals:
        return None
    explicit_endpoints = sorted(
        {
            str(item.get("endpoint"))
            for item in signals
            if item.get("endpoint")
        }
    )
    stalled_endpoint: str | None = explicit_endpoints[0] if len(explicit_endpoints) == 1 else None
    return {
        "observed": bool(observed_any or triggered_any),
        "triggered": bool(triggered_any),
        "stalled_endpoint": stalled_endpoint,
        "endpoint": stalled_endpoint,
        "workers": _json_safe(workers),
        "coordinator": _json_safe(coordinator_summary),
        "signals": _json_safe(signals),
        "sources": sorted({str(item.get("source")) for item in signals if item.get("source")}),
    }


def collect_disk_io_evidence(evidence: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return explicit observed disk/IO bottleneck evidence or None."""
    info: dict[str, Any] = {"observed": False, "stalled": False, "signals": []}
    disk = evidence.get("disk_io")
    if isinstance(disk, Mapping):
        for key in (
            "stalled",
            "bottleneck",
            "io_stalled",
            "io_counters_stalled",
            "process_d_state",
            "d_state",
            "waited_on_io",
            "disk_io_stalled",
            "disk_io_bottleneck",
            "disk_io_stall",
        ):
            if disk.get(key) is True:
                info["stalled"] = True
                info["observed"] = True
                info["signals"].append({"source": "disk_io", "signal": key})
        state = str(disk.get("process_state") or disk.get("state") or "").strip().upper()
        if state.startswith("D"):
            info["stalled"] = True
            info["observed"] = True
            info["signals"].append({"source": "disk_io", "signal": "process_state", "value": state})
        if disk.get("observed") is True or disk.get("io_available") is True or disk.get("read_bytes") is not None or disk.get("write_bytes") is not None:
            info["observed"] = True
        if disk.get("endpoint"):
            info["endpoint"] = disk.get("endpoint")
        for key in ("reason", "stalled_endpoint", "source"):
            if disk.get(key) is not None:
                info[key] = disk.get(key)
    coordinator = evidence.get("coordinator") if isinstance(evidence.get("coordinator"), Mapping) else {}
    for container, label in ((coordinator, "coordinator"), (evidence, "evidence")):
        for key in (
            "disk_io_stalled",
            "io_counters_stalled",
            "io_stalled",
            "process_d_state",
            "d_state",
            "disk_io_bottleneck",
            "disk_io_stall",
        ):
            if container.get(key) is True:
                info["stalled"] = True
                info["observed"] = True
                info["signals"].append({"source": label, "signal": key})
        state = str(container.get("process_state") or container.get("io_state") or "").strip().upper()
        if state.startswith("D"):
            info["stalled"] = True
            info["observed"] = True
            info["signals"].append({"source": label, "signal": "process_state", "value": state})
        nested = container.get("disk_io")
        if isinstance(nested, Mapping) and nested is not disk:
            nested_ev = collect_disk_io_evidence({"disk_io": nested})
            if nested_ev and nested_ev.get("stalled"):
                info["stalled"] = True
                info["observed"] = True
                info["signals"].extend(nested_ev.get("signals") or [])
                for key in ("endpoint", "reason", "source"):
                    if info.get(key) is None and nested_ev.get(key) is not None:
                        info[key] = nested_ev.get(key)
    if not info["observed"]:
        return None
    if info.get("reason") is None and info.get("signals"):
        first = info["signals"][0]
        info["reason"] = f"observed {first.get('signal')} ({first.get('source')})"
    return _json_safe(info)


# ---------------------------------------------------------------------------
# Pure classifier
# ---------------------------------------------------------------------------


def _preserve_category(evidence: Mapping[str, Any]) -> str | None:
    for key in (
        "existing_category",
        "failure_category",
        "previous_category",
        "requested_category",
        "category",
    ):
        value = evidence.get(key)
        if isinstance(value, str) and value.strip() in PRESERVED_CATEGORIES:
            return value.strip()
    if evidence.get("timed_out") is True:
        return CATEGORY_TIMEOUT
    return None


def _activity_sources(
    evidence: Mapping[str, Any],
    endpoints_rows: list[Mapping[str, Any]],
    now: float,
    timeout: float,
) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    seen: set[tuple[str, float]] = set()

    def add(source: str, value: Any) -> None:
        timestamp = _finite_number(value)
        if timestamp is None:
            return
        key = (source, timestamp)
        if key in seen:
            return
        seen.add(key)
        age = max(0.0, now - timestamp)
        sources.append(
            {
                "source": source,
                "at": timestamp,
                "age_s": round(age, 3),
                "within_window": age < timeout,
            }
        )

    for key in (
        "last_progress_at",
        "underlying_last_progress_at",
        "last_activity_at",
        "underlying_activity_at",
        "last_log_at",
        "last_log_line_at",
        "transfer_progress_at",
        "bytes_progress_at",
        "buffers_progress_at",
        "last_transfer_at",
        "bytes_updated_at",
        "buffers_updated_at",
        "socket_activity_at",
        "last_socket_activity_at",
        "last_send_queue_activity_at",
        "io_activity_at",
        "last_io_activity_at",
        "io_counters_changed_at",
        "cpu_activity_at",
        "last_cpu_activity_at",
        "cpu_time_changed_at",
        "process_io_activity_at",
    ):
        add(key, evidence.get(key))
    activity = evidence.get("activity")
    if isinstance(activity, Mapping):
        for key in sorted(activity.keys(), key=str):
            name = str(key)
            if "health" in name.lower() or "poll" in name.lower():
                continue
            add(f"activity.{name}", activity.get(key))
    last_event = evidence.get("last_log_event")
    if isinstance(last_event, Mapping):
        add("last_log_event.at", last_event.get("at"))
    for row in endpoints_rows:
        endpoint = str(row.get("endpoint") or "")
        add(f"endpoint:{endpoint}.last_activity_at", row.get("last_activity_at"))
        add(f"endpoint:{endpoint}.last_progress_at", row.get("last_progress_at"))
        if (
            row.get("send_queue_draining") is True
            or str(row.get("send_queue_trend") or "").lower() == "draining"
        ):
            # A currently observed draining queue is live activity evidence.
            sources.append(
                {
                    "source": f"endpoint:{endpoint}.send_queue_draining",
                    "at": now,
                    "age_s": 0.0,
                    "within_window": True,
                }
            )
    for key in (
        "transfer_active",
        "log_active",
        "send_queue_draining",
        "io_active",
        "cpu_active",
    ):
        if evidence.get(key) is True:
            sources.append(
                {
                    "source": str(key),
                    "at": now,
                    "age_s": 0.0,
                    "within_window": True,
                }
            )
    return sources


def _latest_activity(
    sources: list[Mapping[str, Any]],
) -> dict[str, Any] | None:
    if not sources:
        return None
    # Stable deterministic maximum by timestamp then source name.
    latest = max(
        sources,
        key=lambda item: (float(item.get("at") or 0.0), str(item.get("source") or "")),
    )
    return dict(latest)


def _stale_dashboard_info(
    evidence: Mapping[str, Any],
    *,
    now: float,
    timeout: float,
    inactivity_s: float | None,
    latest_activity: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    stale_after = _nonneg_number(evidence.get("dashboard_stale_after_s"))
    if stale_after is None or stale_after <= 0:
        stale_after = min(10.0, max(2.0, timeout / 18.0))
    dashboard_sources: list[Mapping[str, Any]] = []
    for key in ("dashboard", "dashboard_progress", "snapshot"):
        value = evidence.get(key)
        if isinstance(value, Mapping):
            dashboard_sources.append(value)
    stale_flag = bool(
        evidence.get("stale_dashboard_progress") is True
        or evidence.get("dashboard_progress_stale") is True
        or evidence.get("progress_stale") is True
        or evidence.get("dashboard_stale") is True
    )
    reasons: list[str] = []
    ages: list[float] = []
    for source in dashboard_sources:
        if source.get("stale") is True or source.get("progress_stale") is True:
            stale_flag = True
            reasons.append("dashboard marked stale")
        age_s = _finite_number(
            source.get(
                "age_s",
                source.get("snapshot_age_s", source.get("progress_age_s")),
            )
        )
        if age_s is None:
            age_ms = _finite_number(
                source.get("snapshot_age_ms", source.get("progress_age_ms"))
            )
            if age_ms is not None:
                age_s = age_ms / 1000.0
        if age_s is None:
            age_ms = _finite_number(source.get("age_ms"))
            if age_ms is not None:
                age_s = age_ms / 1000.0
        if age_s is not None and age_s >= 0:
            ages.append(age_s)
            if age_s > stale_after:
                stale_flag = True
                reasons.append(f"dashboard snapshot age {age_s:.1f}s > {stale_after:.1f}s")
        timestamp = None
        for key in (
            "updated_at",
            "observed_at",
            "snapshot_at",
            "progress_at",
            "progress_updated_at",
        ):
            timestamp = _finite_number(source.get(key))
            if timestamp is not None:
                break
        if timestamp is not None:
            age = max(0.0, now - timestamp)
            ages.append(age)
            if age > stale_after:
                stale_flag = True
                reasons.append(f"dashboard timestamp age {age:.1f}s > {stale_after:.1f}s")

    for key in (
        "dashboard_age_s",
        "dashboard_snapshot_age_s",
        "dashboard_progress_age_s",
    ):
        age = _finite_number(evidence.get(key))
        if age is not None and age >= 0:
            ages.append(age)
            if age > stale_after:
                stale_flag = True
                reasons.append(f"dashboard age {age:.1f}s > {stale_after:.1f}s")
    for key in ("dashboard_updated_at", "job_updated_at", "lifecycle_updated_at"):
        timestamp = _finite_number(evidence.get(key))
        if timestamp is not None and now - timestamp > stale_after:
            stale_flag = True
            reasons.append(f"{key} age {max(0.0, now - timestamp):.1f}s > {stale_after:.1f}s")
    # Underlying activity more recent than the dashboard snapshot.
    underlying_at = None
    for key in ("underlying_last_progress_at", "underlying_activity_at"):
        candidate = _finite_number(evidence.get(key))
        if candidate is not None and (underlying_at is None or candidate > underlying_at):
            underlying_at = candidate
    if latest_activity is not None and latest_activity.get("source") not in {
        "dashboard",
        "dashboard_progress",
    }:
        candidate = _finite_number(latest_activity.get("at"))
        if candidate is not None:
            underlying_at = max(candidate, underlying_at or candidate)
    for label in ("job", "lifecycle", "telemetry"):
        source = evidence.get(label)
        if not isinstance(source, Mapping):
            continue
        if source.get("stale") is True or source.get("progress_stale") is True:
            stale_flag = True
            reasons.append(f"{label} progress marked stale")
        for key in ("updated_at", "observed_at", "progress_at"):
            timestamp = _finite_number(source.get(key))
            if timestamp is not None and underlying_at is not None:
                age = max(0.0, now - timestamp)
                if age > stale_after:
                    stale_flag = True
                    reasons.append(
                        f"{label} {key} age {age:.1f}s > {stale_after:.1f}s"
                    )
                if underlying_at - timestamp > stale_after:
                    stale_flag = True
                    reasons.append(
                        f"underlying activity is {underlying_at - timestamp:.1f}s "
                        f"newer than {label}"
                    )
    for key in ("dashboard_updated_at", "dashboard_progress_at", "snapshot_at"):
        timestamp = _finite_number(evidence.get(key))
        if timestamp is not None and underlying_at is not None and underlying_at - timestamp > stale_after:
            stale_flag = True
            reasons.append(
                f"underlying activity is {underlying_at - timestamp:.1f}s newer than dashboard"
            )

    if not stale_flag:
        return None
    underlying_recent = inactivity_s is None or inactivity_s < timeout
    return {
        "stale": True,
        "effective": bool(underlying_recent),
        "stale_after_s": stale_after,
        "dashboard_age_s": round(max(ages), 3) if ages else None,
        "reasons": reasons or ["stale dashboard progress flag set"],
        "underlying_activity_within_window": bool(underlying_recent),
    }


def rank_endpoint_evidence(
    endpoints: Any,
    *,
    configured_endpoints: Iterable[Any] | None = None,
) -> list[dict[str, Any]]:
    """Deterministically score observed per-endpoint stall evidence."""
    rows: list[dict[str, Any]] = []
    if isinstance(endpoints, Mapping):
        for key, value in endpoints.items():
            if isinstance(value, Mapping):
                row = dict(value)
                row.setdefault("endpoint", key)
                rows.append(row)
    elif isinstance(endpoints, (list, tuple)):
        for value in endpoints:
            if isinstance(value, Mapping):
                rows.append(dict(value))
    names = list(configured_endpoints or [])
    if not names:
        names = [str(row.get("endpoint") or "") for row in rows if row.get("endpoint")]

    ranked: list[dict[str, Any]] = []
    for row in rows:
        endpoint = str(row.get("endpoint") or row.get("rpc_endpoint") or "").strip()
        if not endpoint:
            continue
        signals: list[dict[str, Any]] = []
        score = 0

        tx = _int_value(row.get("send_queue_bytes", row.get("tx_queue_bytes")))
        if tx is not None and tx < 0:
            tx = None
        stuck = row.get("send_queue_stuck")
        trend_override = str(row.get("send_queue_trend") or "").lower()
        if not isinstance(stuck, bool) and isinstance(row.get("send_queue_history"), (list, tuple)):
            assessed = evaluate_send_queue_stuck(row.get("send_queue_history"))
            stuck = assessed.get("stuck")
            if not trend_override and assessed.get("trend"):
                trend_override = str(assessed.get("trend"))
        if stuck is True:
            score += 100
            signals.append(
                {
                    "code": "send_queue_stuck",
                    "score": 100,
                    "send_queue_bytes": tx,
                    "reason": row.get("send_queue_stuck_reason"),
                }
            )
        elif row.get("send_queue_non_draining") is True or row.get("non_draining") is True:
            score += 95
            signals.append(
                {
                    "code": "send_queue_non_draining",
                    "score": 95,
                    "send_queue_bytes": tx,
                }
            )
        elif tx is not None and tx > 0:
            trend = trend_override
            samples = _int_value(
                row.get("send_queue_samples", row.get("send_queue_observation_count"))
            )
            if trend in {"stuck", "increasing"} and (samples is None or samples >= 2):
                score += 90
                signals.append(
                    {
                        "code": "send_queue_non_draining",
                        "score": 90,
                        "send_queue_bytes": tx,
                        "trend": trend,
                    }
                )
            elif trend == "flat" and samples is not None and samples >= 2:
                score += 85
                signals.append(
                    {
                        "code": "send_queue_non_draining",
                        "score": 85,
                        "send_queue_bytes": tx,
                        "trend": trend,
                    }
                )
            elif tx >= HIGH_SEND_QUEUE_BYTES and trend != "draining":
                score += 65
                signals.append(
                    {
                        "code": "high_send_queue",
                        "score": 65,
                        "send_queue_bytes": tx,
                        "threshold_bytes": HIGH_SEND_QUEUE_BYTES,
                    }
                )

        connection_state = str(row.get("connection_state") or "").strip().upper()
        if connection_state in ABNORMAL_CONNECTION_STATES:
            score += 85
            signals.append(
                {
                    "code": "abnormal_connection_state",
                    "score": 85,
                    "connection_state": connection_state,
                }
            )
        elif connection_state in ABSENT_CONNECTION_STATES and row.get(
            "socket_observation_available"
        ) is not False:
            score += 55
            signals.append(
                {
                    "code": "connection_absent",
                    "score": 55,
                    "connection_state": connection_state,
                }
            )

        probe = row.get("probe") if isinstance(row.get("probe"), Mapping) else {}
        reachable_value = row.get(
            "reachable", probe.get("reachable") if isinstance(probe, Mapping) else None
        )
        if reachable_value is False:
            score += 95
            signals.append({"code": "unreachable_probe", "score": 95, "reachable": False})
        probe_state = str(
            row.get("probe_state")
            or row.get("probe_status")
            or (probe.get("state") if isinstance(probe, Mapping) else "")
            or ""
        ).strip().lower()
        if probe_state in UNREACHABLE_PROBE_STATES:
            score += 90
            signals.append(
                {
                    "code": "unreachable_probe_state",
                    "score": 90,
                    "probe_state": probe_state,
                }
            )
        if row.get("stalled") is True or row.get("unresponsive") is True:
            score += 90
            signals.append(
                {
                    "code": "endpoint_marked_stalled",
                    "score": 90,
                    "stalled": True,
                }
            )
        error_text = row.get("probe_error") or row.get("transport_error")
        if error_text is None and row.get("error") is not None:
            error_text = row.get("error")
        if isinstance(error_text, str) and _ENDPOINT_ERROR_RE.search(error_text):
            score += 85
            signals.append(
                {
                    "code": "endpoint_error",
                    "score": 85,
                    "error": _compact_text(error_text, 240),
                }
            )

        ranked.append(
            {
                "endpoint": endpoint,
                "endpoint_identity": endpoint_identity(endpoint),
                "score": int(score),
                "signals": signals,
                "evidence": {
                    "connection_state": connection_state or None,
                    "send_queue_bytes": tx,
                    "recv_queue_bytes": _int_value(
                        row.get("recv_queue_bytes", row.get("rx_queue_bytes"))
                    ),
                    "send_queue_stuck": stuck if isinstance(stuck, bool) else None,
                    "send_queue_trend": row.get("send_queue_trend"),
                    "reachable": row.get("reachable") if isinstance(row.get("reachable"), bool) else None,
                    "probe_state": probe_state or None,
                    "socket_observation_available": row.get(
                        "socket_observation_available"
                    )
                    if isinstance(row.get("socket_observation_available"), bool)
                    else None,
                    "worker_rss_mib": row.get("worker_rss_mib"),
                },
            }
        )
    ranked.sort(key=lambda item: (-int(item["score"]), str(item["endpoint"])), reverse=False)
    # Deterministic tie handling: stable by endpoint identity/name for display.
    ranked.sort(key=lambda item: (-int(item["score"]), item["endpoint_identity"], item["endpoint"]))
    return _json_safe(ranked)


def _endpoint_rows(evidence: Mapping[str, Any]) -> list[dict[str, Any]]:
    value = evidence.get("endpoints")
    rows: list[dict[str, Any]] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            if isinstance(item, Mapping):
                row = dict(item)
                row.setdefault("endpoint", key)
                rows.append(row)
    elif isinstance(value, (list, tuple)):
        for item in value:
            if isinstance(item, Mapping):
                rows.append(dict(item))
    return rows


def _configured_endpoints(evidence: Mapping[str, Any], rows: list[Mapping[str, Any]]) -> list[str]:
    configured = []
    raw = evidence.get("configured_endpoints") or evidence.get("rpc_endpoints") or []
    if isinstance(raw, (list, tuple, set)):
        configured.extend(str(value) for value in raw if str(value or "").strip())
    elif isinstance(raw, str):
        configured.extend(part.strip() for part in raw.split(",") if part.strip())
    configured.extend(str(row.get("endpoint")) for row in rows if row.get("endpoint"))
    unique: list[str] = []
    seen: set[str] = set()
    for item in configured:
        if item and item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def _classification(
    category: str,
    reason: str,
    stalled_endpoint: str | None,
    evidence: Mapping[str, Any],
    at: float,
) -> dict[str, Any]:
    return {
        "category": category,
        "label": CATEGORY_LABELS.get(category, category),
        "reason": str(reason),
        "stalled_endpoint": stalled_endpoint,
        "evidence": _json_safe(dict(evidence)),
        "at": float(at),
    }


def classify_load_stall(
    evidence: Mapping[str, Any] | None = None,
    *,
    now: float | None = None,
    inactivity_timeout_s: float | None = None,
    clock: Callable[[], float] | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Classify observed load activity/stall evidence deterministically.

    ``active_slow_transfer`` and ``stale_dashboard_progress`` are informational
    and never recovery triggers.  ``stalled_rpc_endpoint`` is returned only
    when observed per-endpoint evidence has a unique highest-ranked endpoint;
    otherwise an unattributed stall keeps ``stalled_endpoint`` ``None``.
    """
    data: dict[str, Any] = dict(evidence) if isinstance(evidence, Mapping) else {}
    nested_progress = data.get("load_progress")
    if isinstance(nested_progress, Mapping):
        for key in (
            "last_progress_at",
            "last_activity_at",
            "last_log_at",
            "last_log_event",
            "recent_logs",
            "phase",
            "stage",
            "log_phase",
            "progress_pct",
            "progress_source",
            "bytes_completed",
            "bytes_total",
            "buffers_completed",
            "buffers_total",
            "endpoints",
            "coordinator",
            "memory_pressure",
            "disk_io",
            "started_at",
            "activity",
        ):
            if data.get(key) is None and nested_progress.get(key) is not None:
                data[key] = nested_progress.get(key)
    if overrides:
        data.update(overrides)
    if now is None:
        now = _finite_number(data.get("now"))
    if now is None and clock is not None:
        now = float(clock())
    if now is None:
        now = float(data.get("evaluated_at") or data.get("at") or 0.0)
    now = float(now)
    timeout = _nonneg_number(inactivity_timeout_s)
    if timeout is None:
        timeout = _nonneg_number(data.get("inactivity_timeout_s"))
    if timeout is None:
        timeout = DEFAULT_LOAD_INACTIVITY_TIMEOUT_S
    if timeout <= 0:
        timeout = DEFAULT_LOAD_INACTIVITY_TIMEOUT_S

    rows = _endpoint_rows(data)
    configured = _configured_endpoints(data, rows)
    activity_sources = _activity_sources(data, rows, now, timeout)
    latest_activity = _latest_activity(activity_sources)
    derived_inactivity: float | None = None
    explicit_inactivity = _finite_number(data.get("inactivity_s"))
    if explicit_inactivity is not None:
        derived_inactivity = max(0.0, float(explicit_inactivity))
    elif latest_activity is not None:
        derived_inactivity = round(
            max(0.0, now - float(latest_activity.get("at") or 0.0)), 3
        )
    else:
        started_at = _finite_number(data.get("started_at"))
        if started_at is not None:
            derived_inactivity = round(max(0.0, now - started_at), 3)
    inactivity_s = derived_inactivity
    window_exceeded = bool(inactivity_s is not None and inactivity_s >= timeout)
    base_evidence: dict[str, Any] = {
        "inactivity_s": inactivity_s,
        "inactivity_timeout_s": timeout,
        "inactivity_window_exceeded": window_exceeded,
        "latest_activity": latest_activity,
        "activity_sources": activity_sources[-24:],
        "last_progress_at": _finite_number(data.get("last_progress_at")),
        "phase": data.get("phase") or data.get("stage"),
        "stage": data.get("stage"),
        "log_phase": data.get("log_phase"),
        "progress_pct": _finite_number(data.get("progress_pct")),
        "progress_source": data.get("progress_source"),
        "configured_endpoints": configured,
        "bytes_completed": _int_value(data.get("bytes_completed")),
        "bytes_total": _int_value(data.get("bytes_total")),
        "buffers_completed": _int_value(data.get("buffers_completed")),
        "buffers_total": _int_value(data.get("buffers_total")),
    }

    # 1) Operator cancellation is never turned into automatic stall recovery.
    cancelled = bool(
        data.get("operator_cancelled") is True
        or data.get("cancelled") is True
        or data.get("cancel_requested") is True
        or str(data.get("existing_category") or data.get("failure_category") or "") == "cancelled"
    )
    if cancelled:
        return _classification(
            CATEGORY_CANCELLED,
            str(data.get("cancel_reason") or data.get("reason") or "Load cancelled by operator."),
            None,
            {**base_evidence, "operator_cancelled": True},
            now,
        )

    # 2) Observed memory pressure / allocation error evidence.
    memory_summary = collect_memory_pressure_signals(
        data, configured_endpoints=configured
    )
    if memory_summary is not None:
        base_evidence["memory_pressure"] = memory_summary
    if memory_summary is not None and memory_summary.get("triggered"):
        endpoint = memory_summary.get("stalled_endpoint")
        first_signal = next(
            (item for item in memory_summary.get("signals") or [] if item.get("triggered")),
            None,
        )
        reason_bits = []
        if first_signal:
            detail = first_signal.get("reason") or first_signal.get("text")
            if detail:
                reason_bits.append(str(detail))
            elif first_signal.get("kind"):
                reason_bits.append(str(first_signal.get("kind")))
        if endpoint:
            reason_bits.append(f"endpoint {endpoint}")
        reason = "Observed memory pressure: " + (
            "; ".join(reason_bits) if reason_bits else "worker/coordinator pressure or OOM/allocation evidence"
        )
        return _classification(
            CATEGORY_MEMORY_PRESSURE,
            reason[:500],
            endpoint,
            base_evidence,
            now,
        )

    # 3) Explicit observed disk IO bottleneck (never inferred from lack of logs).
    disk_summary = collect_disk_io_evidence(data)
    if disk_summary is not None:
        base_evidence["disk_io"] = disk_summary
    if disk_summary is not None and disk_summary.get("stalled"):
        endpoint = disk_summary.get("endpoint")
        if not endpoint:
            text_candidates = [data.get("error"), data.get("reason")]
            for value in text_candidates:
                endpoint = extract_endpoint_from_text(value, configured)
                if endpoint:
                    break
        detail = disk_summary.get("reason") or "observed process D-state/IO stall"
        reason = f"Observed disk IO bottleneck: {detail}"
        if endpoint:
            reason += f" (endpoint {endpoint})"
        return _classification(
            CATEGORY_DISK_IO_BOTTLENECK,
            reason[:500],
            endpoint,
            base_evidence,
            now,
        )

    # 4) Coordinator process/health failure.
    coordinator = data.get("coordinator") if isinstance(data.get("coordinator"), Mapping) else {}
    coord_failure = False
    coord_evidence: dict[str, Any] = {
        "alive": coordinator.get("alive") if isinstance(coordinator.get("alive"), bool) else None,
        "running": coordinator.get("running") if isinstance(coordinator.get("running"), bool) else None,
        "state": coordinator.get("state"),
        "pid": coordinator.get("pid"),
        "exit_code": coordinator.get("exit_code"),
    }
    if coordinator.get("alive") is False:
        coord_failure = True
    if coordinator.get("running") is False and coordinator.get("alive") is not True:
        # running=False with no observed live process is failure evidence only
        # when a concrete failure state/exit code is present (avoid classifying
        # an unstarted/idle placeholder).
        state_text = str(coordinator.get("state") or "").strip().lower()
        if state_text in COORDINATOR_FAILURE_STATES or coordinator.get("exit_code") is not None:
            coord_failure = True
    state_text = str(coordinator.get("state") or coordinator.get("status") or "").strip().lower()
    if state_text in COORDINATOR_FAILURE_STATES:
        coord_failure = True
    exit_code = coordinator.get("exit_code")
    if exit_code is not None and exit_code != "":
        coord_failure = True
    raw_health = coordinator.get("health")
    health_state = str(
        coordinator.get("health_state")
        or (
            raw_health.get("state")
            if isinstance(raw_health, Mapping)
            else (raw_health if isinstance(raw_health, str) else "")
        )
        or ""
    ).strip().lower()
    health_nested = coordinator.get("health") if isinstance(coordinator.get("health"), Mapping) else {}
    health_status = str(
        coordinator.get("health_status")
        or health_nested.get("status")
        or ""
    ).strip().lower()
    if health_state == "failed":
        coord_failure = True
    if health_state == "unreachable" and coordinator.get("alive") is not True and coordinator.get("alive") is not False:
        # An explicit unreachable health observation without a live process.
        if coordinator.get("state_observed") is True or coordinator.get("observed") is True:
            coord_failure = True
    if health_status in {"failed", "fatal", "crashed"}:
        coord_failure = True
    if coord_failure:
        reason = (
            "Coordinator process/health failure: "
            f"state={coordinator.get('state') or 'unknown'}, "
            f"alive={coordinator.get('alive')}, exit_code={coordinator.get('exit_code')}"
        )
        return _classification(
            CATEGORY_COORDINATOR_FAILURE,
            reason,
            None,
            {**base_evidence, "coordinator": coord_evidence},
            now,
        )

    # 5) Preserve existing explicit failure category where applicable.
    preserved = _preserve_category(data)
    if preserved is not None:
        return _classification(
            preserved,
            str(
                data.get("failure_reason")
                or data.get("reason")
                or f"Failure category preserved: {preserved}"
            ),
            None,
            base_evidence,
            now,
        )

    stale_info = _stale_dashboard_info(
        data,
        now=now,
        timeout=timeout,
        inactivity_s=inactivity_s,
        latest_activity=latest_activity,
    )
    if stale_info is not None:
        base_evidence["stale_dashboard"] = stale_info
        if stale_info.get("effective"):
            reason = (
                "Dashboard progress metadata is stale relative to underlying loader/log "
                "activity (" + "; ".join(stale_info.get("reasons") or []) + "); "
                "honoring observed loader activity instead of cancelling the load."
            )
            return _classification(
                CATEGORY_STALE_DASHBOARD_PROGRESS,
                reason,
                None,
                base_evidence,
                now,
            )

    if not window_exceeded:
        if latest_activity is not None:
            source = latest_activity.get("source")
            age = latest_activity.get("age_s")
            reason = (
                f"Observed loader activity within the inactivity window "
                f"({source} {age}s ago < {timeout:g}s); no stall classification."
            )
        elif inactivity_s is not None:
            reason = (
                f"Load is within the inactivity window ({inactivity_s:g}s < "
                f"{timeout:g}s); no stall evidence observed."
            )
        else:
            reason = (
                "No inactivity timeout has elapsed; no observed stall evidence "
                "attributes a stalled endpoint."
            )
        return _classification(
            CATEGORY_ACTIVE_SLOW_TRANSFER,
            reason,
            None,
            base_evidence,
            now,
        )

    # 6) Inactivity window exceeded: rank observed per-endpoint evidence.
    ranked = rank_endpoint_evidence(rows, configured_endpoints=configured)
    base_evidence["endpoint_ranking"] = ranked
    positive = [item for item in ranked if int(item.get("score") or 0) > 0]
    if positive:
        top = positive[0]
        top_score = int(top.get("score") or 0)
        tied = [
            item
            for item in positive
            if int(item.get("score") or 0) == top_score
        ]
        # Multiple distinct endpoints with identical top evidence is ambiguous:
        # do not guess one.  Alias duplicates for the same host/port identity are
        # not distinct endpoints.
        distinct_tied = []
        seen_tie_identities: set[str] = set()
        for item in tied:
            identity = str(item.get("endpoint_identity") or endpoint_identity(item.get("endpoint")))
            if identity not in seen_tie_identities:
                seen_tie_identities.add(identity)
                distinct_tied.append(item)
        if len(distinct_tied) == 1:
            endpoint = str(top.get("endpoint"))
            signal_labels = ", ".join(
                str(sig.get("code")) for sig in (top.get("signals") or [])[:4]
            )
            reason = (
                f"No observed loader progress for {inactivity_s:.1f}s "
                f"(>= {timeout:g}s inactivity window); endpoint {endpoint} is "
                f"attributed as stalled ({signal_labels or 'observed endpoint evidence'})."
            )
            return _classification(
                CATEGORY_STALLED_RPC_ENDPOINT,
                reason,
                endpoint,
                base_evidence,
                now,
            )
        base_evidence["ambiguous_endpoint_candidates"] = [
            item.get("endpoint") for item in distinct_tied
        ]
        reason = (
            f"No observed loader progress for {inactivity_s:.1f}s (>= {timeout:g}s "
            "inactivity window), but per-endpoint evidence is tied/ambiguous across "
            + ", ".join(str(item.get("endpoint")) for item in distinct_tied)
            + "; no endpoint is fabricated."
        )
        return _classification(
            CATEGORY_STALLED_UNATTRIBUTED,
            reason,
            None,
            base_evidence,
            now,
        )

    reason = (
        f"No observed loader progress for {inactivity_s:.1f}s (>= {timeout:g}s "
        "inactivity window); no observed per-endpoint socket/connection/probe "
        "evidence attributes a single failed RPC endpoint."
    )
    return _classification(
        CATEGORY_STALLED_UNATTRIBUTED,
        reason,
        None,
        base_evidence,
        now,
    )


classify = classify_load_stall
classify_stall = classify_load_stall
classify_load_failure = classify_load_stall
get_load_inactivity_timeout_s = load_inactivity_timeout_s
get_stall_replan_retries = stall_replan_retries
get_stall_recovery_enabled = stall_recovery_enabled
sample_local_tcp_sockets = sample_proc_net_sockets


def is_stall_recovery_trigger(classification: Mapping[str, Any] | None) -> bool:
    if not isinstance(classification, Mapping):
        return False
    category = str(classification.get("category") or "").strip()
    if category in NON_RECOVERY_CATEGORIES or category not in STALL_RECOVERY_CATEGORIES:
        return False
    # Never recover an unattributed/stalled category without an explicit
    # excluded endpoint?  The loader decides how to fail precisely; the category
    # itself is a real stall signal, so return True for real stall categories.
    return category in STALL_RECOVERY_CATEGORIES


def default_classification(at: float = 0.0, *, category: str = CATEGORY_IDLE, reason: str | None = None) -> dict[str, Any]:
    return _classification(
        category,
        reason or CATEGORY_LABELS.get(category, category),
        None,
        {},
        float(at),
    )


__all__ = [
    "ABNORMAL_CONNECTION_STATES",
    "CATEGORY_ACTIVE_SLOW_TRANSFER",
    "CATEGORY_CANCELLED",
    "CATEGORY_COORDINATOR_FAILURE",
    "CATEGORY_DISK_IO_BOTTLENECK",
    "CATEGORY_IDLE",
    "CATEGORY_LABELS",
    "CATEGORY_MEMORY_PRESSURE",
    "CATEGORY_STALLED_RPC_ENDPOINT",
    "CATEGORY_STALLED_UNATTRIBUTED",
    "CATEGORY_STALE_DASHBOARD_PROGRESS",
    "CATEGORY_SUCCEEDED",
    "CATEGORY_TIMEOUT",
    "DEFAULT_LOAD_INACTIVITY_TIMEOUT_S",
    "DEFAULT_STALL_QUEUE_MIN_DURATION_S",
    "DEFAULT_STALL_QUEUE_MIN_SAMPLES",
    "DEFAULT_STALL_RECOVERY_ENABLED",
    "DEFAULT_STALL_REPLAN_RETRIES",
    "ENV_LOAD_INACTIVITY_TIMEOUT_S",
    "ENV_STALL_RECOVERY_ENABLED",
    "ENV_STALL_REPLAN_RETRIES",
    "EndpointSocketTracker",
    "HIGH_SEND_QUEUE_BYTES",
    "NON_RECOVERY_CATEGORIES",
    "PRESERVED_CATEGORIES",
    "SCHEMA_VERSION",
    "STALL_RECOVERY_CATEGORIES",
    "TCP_STATE_NAMES",
    "classify",
    "classify_load_failure",
    "classify_load_stall",
    "classify_stall",
    "collect_disk_io_evidence",
    "get_load_inactivity_timeout_s",
    "get_stall_recovery_enabled",
    "get_stall_replan_retries",
    "sample_local_tcp_sockets",
    "collect_memory_pressure_signals",
    "default_classification",
    "endpoint_identity",
    "evaluate_send_queue_stuck",
    "extract_endpoint_from_text",
    "is_stall_recovery_trigger",
    "load_inactivity_timeout_s",
    "load_stall_config",
    "match_endpoint_socket",
    "normalize_endpoint",
    "observe_endpoint_socket",
    "parse_proc_net_sockets",
    "parse_proc_net_tcp",
    "parse_proc_net_tcp6",
    "rank_endpoint_evidence",
    "sample_proc_net_sockets",
    "split_endpoint",
    "stall_recovery_enabled",
    "stall_replan_retries",
]
