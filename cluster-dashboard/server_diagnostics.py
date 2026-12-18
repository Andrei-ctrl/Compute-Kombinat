"""Persistent llama-server launch / crash diagnostics under MODELS_DIR/diagnostics."""

from __future__ import annotations

import json
import os
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from envfile import env

_ENV_PREFIXES = ("LLAMA_", "RPC_", "SCHEDULE_", "MODELS_", "PLACEMENT_", "LOAD_")
_ENV_EXACT = frozenset(
    {
        "SCHEDULE_MODE",
        "PLACEMENT_MARGIN_MIB",
        "LOAD_RETRIES",
        "LLAMA_DEBUG",
        "LLAMA_SERVER_HOST",
        "LLAMA_SERVER_PORT",
        "LOCAL_LLAMA_SERVER",
        "MODELS_DIR",
        "PATH",
        "PROCESSOR_ARCHITECTURE",
        "COMPUTERNAME",
    }
)

_FLASH_ATTN_VALUES = frozenset({"off", "on", "auto"})
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


def safe_runtime_enabled() -> bool:
    """Return whether the bounded diagnostic runtime is explicitly enabled.

    Systemd deployments may provide LLAMA_* values in a unit EnvironmentFile,
    which can mask the dashboard dotenv file.  This separate switch is kept
    outside that namespace so the operator can request the known-safe launch
    flags without editing a unit file.
    """
    value = env("COMPUTE_KOMBINAT_SAFE_RUNTIME", "").strip().lower()
    return value in _TRUE_VALUES


def flash_attention_mode() -> str | None:
    """Return the validated ``-fa`` mode requested through the environment.

    An unset or invalid value keeps llama.cpp's build default. Invalid values
    are ignored so a typo cannot inject an arbitrary argument into a launch.
    """
    if safe_runtime_enabled():
        return "off"
    value = env("LLAMA_FLASH_ATTN", "").strip().lower()
    if value in _FLASH_ATTN_VALUES:
        return value
    return None


def no_warmup_enabled() -> bool:
    """Return whether the opt-in ``--no-warmup`` launch flag is enabled."""
    if safe_runtime_enabled():
        return True
    value = env("LLAMA_NO_WARMUP", "").strip().lower()
    return value in _TRUE_VALUES


def runtime_flags_snapshot() -> dict[str, Any]:
    """Effective diagnostic runtime flags, independent of raw env spelling."""
    return {
        "flash_attn": flash_attention_mode(),
        "no_warmup": no_warmup_enabled(),
        "safe_runtime": safe_runtime_enabled(),
        "fit": "off" if safe_runtime_enabled() else None,
        "tensor_split_override": safe_tensor_split_override(),
    }


def safe_tensor_split_override() -> str | None:
    """Return a validated diagnostic tensor split, when explicitly supplied.

    This is intentionally opt-in and only active with ``safe_runtime``. It is
    used for a measured placement canary when the generic scheduler has no
    device timing data and otherwise chooses a pathological one-layer split
    for small accelerators.
    """
    if not safe_runtime_enabled():
        return None
    raw = env("COMPUTE_KOMBINAT_SAFE_TENSOR_SPLIT", "").strip()
    if not raw:
        return None
    parts = [part.strip() for part in raw.split(",")]
    if not parts or any(not part.isdigit() or int(part) <= 0 for part in parts):
        return None
    return ",".join(str(int(part)) for part in parts)


def llama_runtime_args() -> list[str]:
    """Build validated optional llama-server runtime arguments.

    The empty environment produces an empty list, preserving historical
    command lines byte-for-byte. Only the documented enum and boolean values
    can add arguments.
    """
    args: list[str] = []
    flash_attn = flash_attention_mode()
    if flash_attn is not None:
        args.extend(["-fa", flash_attn])
    if no_warmup_enabled():
        args.append("--no-warmup")
    if safe_runtime_enabled():
        # Preserve the scheduler's explicit tensor split. llama.cpp's default
        # fit pass can collapse a heterogeneous plan onto one large CPU pool.
        args.extend(["--fit", "off"])
    return args


def diagnostics_root(models_dir: Path | None = None) -> Path:
    root = models_dir or Path(env("MODELS_DIR", r"D:\models"))
    override = env("DIAGNOSTICS_DIR", "").strip()
    if override:
        return Path(override)
    return root / "diagnostics"


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _session_folder_name(model_hint: str = "") -> str:
    local = datetime.now().strftime("%Y%m%d-%H%M%S")
    slug = "".join(c if c.isalnum() or c in "-_" else "-" for c in (model_hint or "model"))[:48]
    slug = slug.strip("-") or "model"
    return f"load-{local}-{slug}"


def collect_env_snapshot() -> dict[str, str]:
    out: dict[str, str] = {}
    for key, value in sorted(os.environ.items()):
        if key in _ENV_EXACT or any(key.startswith(p) for p in _ENV_PREFIXES):
            out[key] = value
    return out


def format_command_line(argv: list[str]) -> str:
    """Single line suitable for launch_command.txt (Windows-friendly quoting)."""
    parts: list[str] = []
    for arg in argv:
        text = str(arg)
        if not text or any(c in text for c in ' \t"'):
            escaped = text.replace('"', '\\"')
            parts.append(f'"{escaped}"')
        else:
            parts.append(text)
    return " ".join(parts)


def llama_debug_verbose_args() -> list[str]:
    flag = env("LLAMA_DEBUG", "").strip().lower()
    if flag in ("1", "true", "yes", "on"):
        return ["-lv", "4"]
    return []


class DiagnosticsSession:
    """One llama-server load attempt; writes artifacts under session_dir."""

    def __init__(self, session_dir: Path):
        self.session_dir = session_dir
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._finalized = False
        self._peak_working_set = 0
        self._stop_mem = threading.Event()
        self._mem_thread: threading.Thread | None = None
        self._runtime_flags = runtime_flags_snapshot()
        date = datetime.now().strftime("%Y%m%d")
        self._stdout_path = self.session_dir / f"stdout-{date}.log"
        self._stdout = self._stdout_path.open("a", encoding="utf-8", errors="replace")

    @property
    def path(self) -> Path:
        return self.session_dir

    def record_launch(
        self,
        command: list[str],
        placement: dict[str, Any],
        workers: list[dict[str, Any]],
        *,
        meta: dict[str, Any] | None = None,
    ) -> None:
        (self.session_dir / "timestamp.txt").write_text(_utc_stamp() + "\n", encoding="utf-8")
        (self.session_dir / "launch_command.txt").write_text(
            format_command_line(command) + "\n", encoding="utf-8"
        )
        (self.session_dir / "env.json").write_text(
            json.dumps(collect_env_snapshot(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (self.session_dir / "workers.json").write_text(
            json.dumps(workers, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        payload = {
            "placement": placement,
            "model": meta or {},
            "runtime_flags": dict(self._runtime_flags),
        }
        (self.session_dir / "placement_plan.json").write_text(
            json.dumps(payload, indent=2, default=str) + "\n",
            encoding="utf-8",
        )

    def append_log_line(self, line: str) -> None:
        with self._lock:
            self._stdout.write(line if line.endswith("\n") else line + "\n")
            self._stdout.flush()

    def start_memory_watch(self, pid: int) -> None:
        if sys.platform != "win32" or pid <= 0:
            return

        def loop() -> None:
            peak = 0
            while not self._stop_mem.wait(2.0):
                sample = _process_memory_bytes(pid)
                if sample is not None:
                    ws, peak_ws = sample
                    peak = max(peak, ws, peak_ws)
                    with self._lock:
                        self._peak_working_set = max(self._peak_working_set, peak)
            sample = _process_memory_bytes(pid)
            if sample is not None:
                ws, peak_ws = sample
                with self._lock:
                    self._peak_working_set = max(self._peak_working_set, ws, peak_ws, peak)

        self._mem_thread = threading.Thread(target=loop, name="llama-mem-watch", daemon=True)
        self._mem_thread.start()

    def stop_memory_watch(self) -> None:
        self._stop_mem.set()
        if self._mem_thread and self._mem_thread.is_alive():
            self._mem_thread.join(timeout=3)

    def finalize(
        self,
        exit_code: int | None,
        log_tail_lines: list[str],
        *,
        rpc_devices: list[dict[str, Any]] | None = None,
        reason: str = "exit",
    ) -> Path:
        with self._lock:
            if self._finalized:
                return self.session_dir / "exit_report.json"
            self._finalized = True
        self.stop_memory_watch()
        peak = self._peak_working_set
        report = {
            "timestamp": _utc_stamp(),
            "reason": reason,
            "exit_code": exit_code,
            "peak_working_set_bytes": peak or None,
            "log_tail": list(log_tail_lines[-200:]),
            "rpc_devices": rpc_devices,
            "runtime_flags": dict(self._runtime_flags),
            "stdout_log": str(self._stdout_path),
        }
        path = self.session_dir / "exit_report.json"
        path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        try:
            self._stdout.close()
        except OSError:
            pass
        return path

    def close_without_report(self) -> None:
        with self._lock:
            if self._finalized:
                return
            self._finalized = True
        self.stop_memory_watch()
        try:
            self._stdout.close()
        except OSError:
            pass


def begin_session(
    models_dir: Path,
    model_hint: str,
    command: list[str],
    placement: dict[str, Any],
    workers: list[dict[str, Any]],
    meta: dict[str, Any] | None = None,
) -> DiagnosticsSession:
    root = diagnostics_root(models_dir)
    root.mkdir(parents=True, exist_ok=True)
    session = DiagnosticsSession(root / _session_folder_name(model_hint))
    session.record_launch(command, placement, workers, meta=meta)
    (root / "latest.txt").write_text(str(session.path) + "\n", encoding="utf-8")
    return session


def _process_memory_bytes(pid: int) -> tuple[int, int] | None:
    """Return (working_set, peak_working_set) on Windows."""
    if sys.platform != "win32":
        return None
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
        handle = kernel32.OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, pid)
        if not handle:
            return None
        try:
            counters = PROCESS_MEMORY_COUNTERS_EX()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)
            if not psapi.GetProcessMemoryInfo(
                handle,
                ctypes.byref(counters),
                counters.cb,
            ):
                return None
            return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)
        finally:
            kernel32.CloseHandle(handle)
    except (OSError, AttributeError, ValueError):
        return None


def watch_process_exit(
    proc: Any,
    session: DiagnosticsSession,
    log_tail_fn: Callable[[int], list[str]],
    rpc_devices_fn: Callable[[], list[dict[str, Any]] | None] | None = None,
    *,
    reason: str = "exit",
) -> None:
    """Daemon thread: wait for proc, then write exit_report.json."""

    def runner() -> None:
        code: int | None
        try:
            code = proc.wait()
        except Exception:  # noqa: BLE001
            code = getattr(proc, "returncode", None)
        devices = None
        if rpc_devices_fn is not None:
            try:
                devices = rpc_devices_fn()
            except Exception:  # noqa: BLE001
                devices = None
        try:
            session.finalize(
                code,
                log_tail_fn(200),
                rpc_devices=devices,
                reason=reason,
            )
        except OSError:
            pass

    threading.Thread(target=runner, name="llama-exit-watch", daemon=True).start()
