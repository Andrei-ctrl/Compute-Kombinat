"""Bounded, side-effect free process resource sampling helpers.

Only observed values are returned.  Linux reads ``/proc/<pid>/status`` for
``VmRSS`` / ``VmHWM`` and attempts the optional ``/proc/<pid>/io`` counters;
permission errors for the optional IO file turn its fields into ``None``
without losing memory telemetry.  Windows uses an optional injected reader or
the ``GetProcessMemoryInfo`` ctypes pattern; unsupported platforms return a
JSON-serializable payload with null fields and ``available=False``.

The module is pure stdlib and has no live ``/proc`` assumptions in tests:
``proc_root`` and ``platform`` are injectable.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable, Mapping

SUPPORTED_PLATFORMS: tuple[str, ...] = ("linux", "win32")
IO_FIELDS: tuple[str, ...] = ("read_bytes", "write_bytes")


def _unavailable(
    pid: int | None,
    platform_name: str,
    *,
    error: str | None = None,
    io_error: str | None = None,
) -> dict[str, Any]:
    return {
        "pid": pid,
        "platform": platform_name,
        "available": False,
        "memory_available": False,
        "io_available": False,
        "rss_bytes": None,
        "hwm_bytes": None,
        "read_bytes": None,
        "write_bytes": None,
        "error": error,
        "io_error": io_error,
    }


def _valid_pid(pid: Any) -> int | None:
    if isinstance(pid, bool) or not isinstance(pid, int):
        return None
    if pid <= 0:
        return None
    return int(pid)


def _platform_kind(platform: str | None) -> str:
    value = (platform if isinstance(platform, str) and platform else sys.platform)
    value = str(value or "").strip().lower()
    if value.startswith("linux"):
        return "linux"
    if value in {"win32", "windows", "cygwin", "msys"}:
        return "win32"
    return value or "unknown"


def _error_code(exc: BaseException) -> str:
    if isinstance(exc, PermissionError):
        return "permission_denied"
    if isinstance(exc, FileNotFoundError):
        return "process_not_found"
    if isinstance(exc, ProcessLookupError):
        return "process_not_found"
    if isinstance(exc, OSError):
        return f"os_error: {exc.strerror or exc}"[:200]
    return f"{type(exc).__name__}: {exc}"[:200]


def _read_text(path: Path) -> tuple[str | None, str | None]:
    try:
        return path.read_text(encoding="utf-8", errors="replace"), None
    except (OSError, ValueError) as exc:
        return None, _error_code(exc)


def parse_proc_status(text: str) -> tuple[int | None, int | None]:
    """Parse ``VmRSS`` / ``VmHWM`` (kB) from Linux proc status text into bytes."""
    rss_bytes: int | None = None
    hwm_bytes: int | None = None
    for raw in str(text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 2)
        if len(parts) < 2:
            continue
        key = parts[0].rstrip(":")
        if key not in {"VmRSS", "VmHWM"}:
            continue
        number_text = parts[1]
        try:
            kib = int(number_text)
        except ValueError:
            continue
        if kib < 0:
            continue
        value = kib * 1024
        if key == "VmRSS":
            rss_bytes = value
        else:
            hwm_bytes = value
    return rss_bytes, hwm_bytes


def parse_proc_io(text: str) -> tuple[int | None, int | None]:
    """Parse ``read_bytes`` / ``write_bytes`` from Linux proc IO text."""
    read_bytes: int | None = None
    write_bytes: int | None = None
    for raw in str(text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) < 2:
            continue
        key = parts[0].rstrip(":")
        if key not in {"read_bytes", "write_bytes"}:
            continue
        try:
            value = int(parts[1].strip())
        except ValueError:
            continue
        if value < 0:
            continue
        if key == "read_bytes":
            read_bytes = value
        else:
            write_bytes = value
    return read_bytes, write_bytes


def _coerce_memory_pair(value: Any) -> tuple[int | None, int | None]:
    """Normalize injected Windows memory reader output to (rss, hwm) bytes."""
    if value is None:
        return None, None
    if isinstance(value, Mapping):
        def _pick(*keys: str) -> int | None:
            for key in keys:
                raw = value.get(key)
                if raw is None or isinstance(raw, bool):
                    continue
                try:
                    parsed = int(raw)
                except (TypeError, ValueError):
                    continue
                if parsed >= 0:
                    return parsed
            return None

        return (
            _pick(
                "rss_bytes",
                "rss",
                "WorkingSetSize",
                "working_set_bytes",
                "working_set",
            ),
            _pick(
                "hwm_bytes",
                "hwm",
                "peak_rss_bytes",
                "PeakWorkingSetSize",
                "peak_working_set_bytes",
                "peak_working_set",
            ),
        )
    if isinstance(value, (tuple, list)):
        if len(value) >= 2:
            try:
                rss = int(value[0]) if value[0] is not None else None
                hwm = int(value[1]) if value[1] is not None else None
            except (TypeError, ValueError):
                return None, None
            if isinstance(value[0], bool) or isinstance(value[1], bool):
                return None, None
            return (
                rss if rss is not None and rss >= 0 else None,
                hwm if hwm is not None and hwm >= 0 else None,
            )
    return None, None


def _coerce_io_pair(value: Any) -> tuple[int | None, int | None]:
    if value is None:
        return None, None
    if isinstance(value, Mapping):
        def _pick(*keys: str) -> int | None:
            for key in keys:
                raw = value.get(key)
                if raw is None or isinstance(raw, bool):
                    continue
                try:
                    parsed = int(raw)
                except (TypeError, ValueError):
                    continue
                if parsed >= 0:
                    return parsed
            return None

        return (
            _pick("read_bytes", "read"),
            _pick("write_bytes", "write"),
        )
    if isinstance(value, (tuple, list)) and len(value) >= 2:
        try:
            read = int(value[0]) if value[0] is not None else None
            write = int(value[1]) if value[1] is not None else None
        except (TypeError, ValueError):
            return None, None
        if isinstance(value[0], bool) or isinstance(value[1], bool):
            return None, None
        return (
            read if read is not None and read >= 0 else None,
            write if write is not None and write >= 0 else None,
        )
    return None, None


def _windows_process_memory(pid: int) -> tuple[int | None, int | None]:
    """Read Windows working set / peak working set via ctypes (optional)."""
    if sys.platform != "win32":
        return None, None
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        psapi = ctypes.WinDLL("psapi")
        kernel32 = ctypes.WinDLL("kernel32")
        PROCESS_QUERY_INFORMATION = 0x0400
        PROCESS_VM_READ = 0x0010
        handle = kernel32.OpenProcess(
            PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, int(pid)
        )
        if not handle:
            return None, None
        try:
            counters = PROCESS_MEMORY_COUNTERS_EX()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)
            if not psapi.GetProcessMemoryInfo(
                handle,
                ctypes.byref(counters),
                counters.cb,
            ):
                return None, None
            return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)
        finally:
            kernel32.CloseHandle(handle)
    except (OSError, AttributeError, ValueError, TypeError):
        return None, None


def sample_process(
    pid: Any,
    *,
    proc_root: str | Path = "/proc",
    platform: str | None = None,
    windows_memory_reader: Callable[[int], Any] | None = None,
    windows_io_reader: Callable[[int], Any] | None = None,
) -> dict[str, Any]:
    """Sample RSS/HWM (and optional IO) for ``pid`` without inventing values.

    The return value is JSON-serializable and never raises for bad PIDs,
    missing proc entries, permission errors or unsupported platforms.
    """
    kind = _platform_kind(platform)
    valid_pid = _valid_pid(pid)
    if valid_pid is None:
        return _unavailable(None, kind, error="invalid pid")

    if kind == "linux":
        root = Path(proc_root) if proc_root is not None else Path("/proc")
        process_dir = root / str(valid_pid)
        status_text, status_error = _read_text(process_dir / "status")
        if status_text is None:
            return _unavailable(valid_pid, kind, error=status_error)
        rss_bytes, hwm_bytes = parse_proc_status(status_text)
        memory_available = rss_bytes is not None or hwm_bytes is not None
        read_bytes: int | None = None
        write_bytes: int | None = None
        io_available = False
        io_error: str | None = None
        io_text, io_read_error = _read_text(process_dir / "io")
        if io_text is None:
            # /proc/<pid>/io is optional and often permission restricted.
            io_error = io_read_error
        else:
            read_bytes, write_bytes = parse_proc_io(io_text)
            io_available = read_bytes is not None or write_bytes is not None
        available = memory_available or io_available
        error = None
        if not memory_available:
            error = "memory counters unavailable"
        return {
            "pid": valid_pid,
            "platform": kind,
            "available": available,
            "memory_available": memory_available,
            "io_available": io_available,
            "rss_bytes": rss_bytes,
            "hwm_bytes": hwm_bytes,
            "read_bytes": read_bytes,
            "write_bytes": write_bytes,
            "error": error,
            "io_error": io_error,
        }

    if kind == "win32":
        reader = windows_memory_reader or _windows_process_memory
        error: str | None = None
        try:
            rss_bytes, hwm_bytes = _coerce_memory_pair(reader(valid_pid))
        except Exception as exc:  # noqa: BLE001 - probe failures are data
            rss_bytes, hwm_bytes = None, None
            error = _error_code(exc)
        memory_available = rss_bytes is not None or hwm_bytes is not None
        if not memory_available and error is None:
            error = "memory counters unavailable"
        read_bytes = None
        write_bytes = None
        io_error: str | None = None
        io_available = False
        if windows_io_reader is not None:
            try:
                read_bytes, write_bytes = _coerce_io_pair(
                    windows_io_reader(valid_pid)
                )
                io_available = read_bytes is not None or write_bytes is not None
                if not io_available:
                    io_error = "io counters unavailable"
            except Exception as exc:  # noqa: BLE001 - optional IO is best effort
                io_error = _error_code(exc)
        else:
            io_error = "unsupported_platform"
        return {
            "pid": valid_pid,
            "platform": kind,
            "available": memory_available or io_available,
            "memory_available": memory_available,
            "io_available": io_available,
            "rss_bytes": rss_bytes,
            "hwm_bytes": hwm_bytes,
            "read_bytes": read_bytes,
            "write_bytes": write_bytes,
            "error": error,
            "io_error": io_error,
        }

    return _unavailable(
        valid_pid,
        kind,
        error="unsupported_platform",
        io_error="unsupported_platform",
    )


__all__ = [
    "IO_FIELDS",
    "SUPPORTED_PLATFORMS",
    "parse_proc_io",
    "parse_proc_status",
    "sample_process",
]
