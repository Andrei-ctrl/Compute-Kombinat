"""Pure load-progress telemetry for llama.cpp model loads.

This module parses runtime log lines into bounded load phases and tracks only
observed facts: the latest log phase, ``last_log_at``, ordered
``phases_seen``/phase metadata, health state transitions, process RSS/HWM and
optional IO samples from :mod:`process_probe`, and the last real progress
signal (log-phase event).  Liveness checks and repeated HTTP 503 health polls
never reset or fabricate progress, and no rate/ETA/progress percentage is
invented, including from ``tensor_split`` values.

All timestamps come from an injectable clock and snapshots are
JSON-serializable.
"""

from __future__ import annotations

import math
import re
import time
from typing import Any, Callable, Iterable, Mapping

import process_probe

# Canonical log phases.
PHASE_METADATA = "metadata"
PHASE_TENSORS_START = "tensors_start"
PHASE_OFFLOAD = "offload"
PHASE_RPC_BUFFERS = "rpc_buffers"
PHASE_CONTEXT_INIT = "context_init"
PHASE_MODEL_LOADED = "model_loaded"
PHASE_LISTENING = "listening"
PHASE_ERROR = "error"
LOG_PHASES: tuple[str, ...] = (
    PHASE_METADATA,
    PHASE_TENSORS_START,
    PHASE_OFFLOAD,
    PHASE_RPC_BUFFERS,
    PHASE_CONTEXT_INIT,
    PHASE_MODEL_LOADED,
    PHASE_LISTENING,
)
PHASES: tuple[str, ...] = LOG_PHASES + (PHASE_ERROR,)

ERROR_KIND_ALLOCATION = "allocation"
ERROR_KIND_LOAD = "load"
ERROR_KINDS: tuple[str, ...] = (ERROR_KIND_ALLOCATION, ERROR_KIND_LOAD)

# Health states.
HEALTH_UNKNOWN = "unknown"
HEALTH_ALIVE = "alive"
HEALTH_NOT_READY = "not_ready"
HEALTH_HEALTHY = "healthy"
HEALTH_UNHEALTHY = "unhealthy"
HEALTH_UNREACHABLE = "unreachable"
HEALTH_FAILED = "failed"
HEALTH_STATES: tuple[str, ...] = (
    HEALTH_UNKNOWN,
    HEALTH_ALIVE,
    HEALTH_NOT_READY,
    HEALTH_HEALTHY,
    HEALTH_UNHEALTHY,
    HEALTH_UNREACHABLE,
    HEALTH_FAILED,
)

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

_ALLOCATION_ERROR_RE = re.compile(
    r"(?:failed to allocate|failed to alloc\b|alloc_buffer.*\bfail|"
    r"unable to allocate|cannot allocate|out of memory|"
    r"\boom\b|allocation failed|not enough memory|insufficient memory|"
    r"buffer allocation failed|failed to create[^\n]*\bbuffer\b)",
    re.IGNORECASE,
)
_LOAD_ERROR_RE = re.compile(
    r"(?:failed to load|error loading|failed loading|could not load|"
    r"unable to load|load model failed|load_model[^\n]*\bfail|"
    r"llama_model_loader[^\n]*\b(?:fail|error)|failed to open|"
    r"failed to read|no such file|invalid gguf|unknown model|"
    r"unsupported model|failed to initialize|\bfailed\b|\bfatal\b|"
    r"^\s*[0-9.]+\s+E\s+)",
    re.IGNORECASE,
)

_LISTENING_RE = re.compile(
    r"(?:\bHTTP server is listening\b|\bserver listening\b|\blistening on\b|"
    r"\blistening\b)",
    re.IGNORECASE,
)
_MODEL_LOADED_RE = re.compile(
    r"\bmodel(?: is)? loaded\b|\bserver_run_i:\s*model loaded\b",
    re.IGNORECASE,
)
_OFFLOAD_RE = re.compile(
    r"\boffload(?:ing|ed|s)?\b",
    re.IGNORECASE,
)
_RPC_BUFFER_RE = re.compile(
    r"(?:\b(?:RPC\d+|CUDA\d+|GPU\d+|CPU(?:_Mapped)?)\b[^\n]*\bbuffer\s*size\s*=|"
    r"\b(?:model|KV|compute|RS)\s+buffer\s+size\s*=)",
    re.IGNORECASE,
)
_CONTEXT_INIT_RE = re.compile(
    r"(?:constructing llama_context|\bllama_context\b|\bllama_kv_cache\b|"
    r"\bllama_memory\w*\b|\bsched_reserve\b|initializing context|"
    r"context init|initialize context|\bn_ctx\s*=|\bllama_context\s*:)",
    re.IGNORECASE,
)
_TENSORS_START_RE = re.compile(
    r"(?:loading model tensors|model tensors|\bload_tensors\s*:|"
    r"loading tensors)",
    re.IGNORECASE,
)
_METADATA_RE = re.compile(
    r"(?:loaded\s+meta\s*data|dumping metadata|\bllama_model_loader:\s*-?\s*kv\b|"
    r"\bprint_info:|\bmetadata\b)",
    re.IGNORECASE,
)

_HEALTH_SYNONYMS: dict[str, str] = {
    "ok": HEALTH_HEALTHY,
    "up": HEALTH_HEALTHY,
    "ready": HEALTH_HEALTHY,
    "serving": HEALTH_HEALTHY,
    "healthy": HEALTH_HEALTHY,
    "200": HEALTH_HEALTHY,
    "unhealthy": HEALTH_UNHEALTHY,
    "down": HEALTH_UNREACHABLE,
    "unreachable": HEALTH_UNREACHABLE,
    "connection_refused": HEALTH_UNREACHABLE,
    "refused": HEALTH_UNREACHABLE,
    "not_ready": HEALTH_NOT_READY,
    "notready": HEALTH_NOT_READY,
    "loading": HEALTH_NOT_READY,
    "starting": HEALTH_NOT_READY,
    "initializing": HEALTH_NOT_READY,
    "warming": HEALTH_NOT_READY,
    "503": HEALTH_NOT_READY,
    "alive": HEALTH_ALIVE,
    "live": HEALTH_ALIVE,
    "liveness": HEALTH_ALIVE,
    "reachable": HEALTH_ALIVE,
    "tcp_open": HEALTH_ALIVE,
    "failed": HEALTH_FAILED,
    "fatal": HEALTH_FAILED,
    "unknown": HEALTH_UNKNOWN,
}


def _clean_text(value: Any) -> str:
    if isinstance(value, (bytes, bytearray)):
        text = bytes(value).decode("utf-8", errors="replace")
    else:
        text = str(value)
    text = _ANSI_RE.sub("", text)
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        parsed = int(value)
        return parsed if parsed >= 0 else None
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _json_safe(value: Any, *, _depth: int = 0) -> Any:
    """Recursively convert values into JSON-serializable observed primitives."""
    if _depth > 12:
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
    try:
        return str(value)
    except Exception:  # pragma: no cover - defensive for hostile objects
        return None


def _copy_json(value: Any) -> Any:
    return _json_safe(value)


def parse_log_line(line: Any) -> dict[str, Any] | None:
    """Classify one llama.cpp log line into a load phase event.

    Returns ``None`` for unrelated lines.  Allocation/load failures return
    ``phase='error'`` with ``error_kind`` set.  No numeric progress, rate,
    ETA or layer counts are derived from tensor-split lines.
    """
    if line is None or not isinstance(line, (str, bytes, bytearray)):
        return None
    text = _clean_text(line)
    if not text:
        return None

    error_kind: str | None = None
    if _ALLOCATION_ERROR_RE.search(text):
        error_kind = ERROR_KIND_ALLOCATION
    elif _LOAD_ERROR_RE.search(text):
        error_kind = ERROR_KIND_LOAD

    if error_kind is not None:
        return {
            "phase": PHASE_ERROR,
            "line": text,
            "is_error": True,
            "error_kind": error_kind,
            "severity": "error",
            "progress": False,
            "error": text,
        }

    phase: str | None = None
    if _LISTENING_RE.search(text):
        phase = PHASE_LISTENING
    elif _MODEL_LOADED_RE.search(text):
        phase = PHASE_MODEL_LOADED
    elif _OFFLOAD_RE.search(text):
        phase = PHASE_OFFLOAD
    elif _RPC_BUFFER_RE.search(text):
        phase = PHASE_RPC_BUFFERS
    elif _CONTEXT_INIT_RE.search(text):
        phase = PHASE_CONTEXT_INIT
    elif _TENSORS_START_RE.search(text):
        phase = PHASE_TENSORS_START
    elif _METADATA_RE.search(text):
        phase = PHASE_METADATA
    if phase is None:
        return None
    return {
        "phase": phase,
        "line": text,
        "is_error": False,
        "error_kind": None,
        "severity": "info",
        "progress": True,
        "error": None,
    }


def parse_log_lines(lines: Any) -> list[dict[str, Any]]:
    """Parse an iterable of log lines (or newline-separated text) into events."""
    if lines is None:
        return []
    if isinstance(lines, (bytes, bytearray)):
        lines = bytes(lines).decode("utf-8", errors="replace")
    if isinstance(lines, str):
        raw_lines: Iterable[Any] = lines.splitlines()
    else:
        raw_lines = lines
    events: list[dict[str, Any]] = []
    for raw in raw_lines:
        if isinstance(raw, (bytes, bytearray)):
            candidates = bytes(raw).decode("utf-8", errors="replace").splitlines() or [""]
        else:
            candidates = str(raw).splitlines() or [""]
        for candidate in candidates:
            event = parse_log_line(candidate)
            if event is not None:
                events.append(event)
    return events


# Common aliases for callers naming the parser differently.
classify_log_line = parse_log_line
parse_line = parse_log_line


class LoadProgressTracker:
    """Track observed load-progress signals across attempts.

    ``snapshot()`` is JSON-serializable and only contains observed values plus
    null placeholders.  Health/liveness observations never move
    ``last_progress_at`` or clear ``phases_seen``/phase/error fields; repeated
    503 polls only update health metadata.
    """

    def __init__(
        self,
        clock: Callable[[], float] | None = None,
        *,
        process_sampler: Callable[[int], Any] | None = None,
        max_attempts: int = 20,
        max_health_transitions: int = 50,
    ) -> None:
        self._clock = clock or time.time
        self._process_sampler = process_sampler or process_probe.sample_process
        self._max_attempts = max(1, int(max_attempts))
        self._max_health_transitions = max(1, int(max_health_transitions))

        self._attempt: int | None = None
        self._started_at: float | None = None
        self._pid: int | None = None
        self._attempt_metadata: dict[str, Any] = {}
        self._archived_attempts: list[dict[str, Any]] = []

        self._phase: str | None = None
        self._last_log_at: float | None = None
        self._phases_seen: list[str] = []
        self._phase_metadata: dict[str, dict[str, Any]] = {}
        self._last_progress_at: float | None = None
        self._last_progress_phase: str | None = None

        self._health: str = HEALTH_UNKNOWN
        self._health_detail: str | None = None
        self._health_status_code: int | None = None
        self._health_polls: int = 0
        self._last_health_at: float | None = None
        self._health_changed_at: float | None = None
        self._health_transitions: list[dict[str, Any]] = []

        self._process: dict[str, Any] | None = None
        self._last_sample_at: float | None = None

        self._error: str | None = None
        self._error_kind: str | None = None
        self._error_at: float | None = None
        self._failed_during_phase: str | None = None

    # -- clock / attempt helpers ------------------------------------------

    def _now(self, now: float | None = None) -> float:
        return float(now if now is not None else self._clock())

    def _ensure_attempt(self, now: float | None = None) -> None:
        if self._attempt is None:
            self._attempt = 1
            self._started_at = self._now(now)

    def begin_attempt(
        self,
        *,
        attempt: int | str | None = None,
        started_at: float | None = None,
        now: float | None = None,
        metadata: Mapping[str, Any] | None = None,
        deployment_id: Any = None,
        request_id: Any = None,
        model: Any = None,
        model_path: Any = None,
        pid: Any = None,
        **extra: Any,
    ) -> dict[str, Any]:
        """Start/archive an attempt and reset only current-attempt observations."""
        if self._attempt is not None:
            self._archived_attempts.append(self._attempt_summary())
            keep = max(0, self._max_attempts - 1)
            if len(self._archived_attempts) > keep:
                self._archived_attempts = (
                    self._archived_attempts[-keep:] if keep else []
                )
        at = float(started_at) if started_at is not None else self._now(now)
        if attempt is None:
            previous = self._attempt
            attempt = (
                previous + 1
                if isinstance(previous, int) and not isinstance(previous, bool)
                else 1
            )
        elif isinstance(attempt, bool) or not isinstance(attempt, (int, str)):
            raise ValueError("attempt must be an int, string, or None")
        meta: dict[str, Any] = {}
        if isinstance(metadata, Mapping):
            meta.update(_copy_json(dict(metadata)))
        for key, value in (
            ("deployment_id", deployment_id),
            ("request_id", request_id),
            ("model", model),
            ("model_path", model_path),
            ("pid", pid),
        ):
            if value is not None and key not in meta:
                meta[key] = _copy_json(value)
        for key, value in extra.items():
            if value is not None and key not in meta:
                meta[key] = _copy_json(value)

        self._attempt = attempt
        self._started_at = at
        self._attempt_metadata = meta
        self._pid = self._coerce_pid(meta.get("pid"))
        self._archived_attempts = [_copy_json(item) for item in self._archived_attempts]

        self._phase = None
        self._last_log_at = None
        self._phases_seen = []
        self._phase_metadata = {}
        self._last_progress_at = None
        self._last_progress_phase = None

        self._health = HEALTH_UNKNOWN
        self._health_detail = None
        self._health_status_code = None
        self._health_polls = 0
        self._last_health_at = None
        self._health_changed_at = None
        self._health_transitions = []

        self._process = None
        self._last_sample_at = None
        self._error = None
        self._error_kind = None
        self._error_at = None
        self._failed_during_phase = None
        return self.snapshot()

    @staticmethod
    def _coerce_pid(value: Any) -> int | None:
        if isinstance(value, bool):
            return None
        if isinstance(value, int) and value > 0:
            return value
        if isinstance(value, str) and value.strip().isdigit():
            parsed = int(value.strip())
            return parsed if parsed > 0 else None
        return None

    def update_attempt_metadata(
        self,
        metadata: Mapping[str, Any] | None = None,
        **fields: Any,
    ) -> dict[str, Any]:
        """Merge caller-supplied attempt metadata without touching observations."""
        at = self._now()
        self._ensure_attempt(at)
        if isinstance(metadata, Mapping):
            self._attempt_metadata.update(_copy_json(dict(metadata)))
        for key, value in fields.items():
            if value is not None:
                self._attempt_metadata[key] = _copy_json(value)
        if "pid" in self._attempt_metadata:
            self._pid = self._coerce_pid(self._attempt_metadata.get("pid"))
        return self.snapshot()

    # -- log phase tracking ------------------------------------------------

    def record_log_line(self, line: Any, *, now: float | None = None) -> dict[str, Any] | None:
        """Observe one log line; only recognized phase events update progress."""
        event = parse_log_line(line)
        if event is None:
            return None
        at = self._now(now)
        self._ensure_attempt(at)
        previous_phase = self._phase
        phase = str(event["phase"])
        if phase not in self._phases_seen:
            self._phases_seen.append(phase)
        metadata = self._phase_metadata.setdefault(
            phase,
            {"first_seen_at": at, "last_seen_at": at, "count": 0},
        )
        metadata["last_seen_at"] = at
        metadata["count"] = int(metadata.get("count") or 0) + 1
        if event.get("is_error"):
            metadata["error_kind"] = event.get("error_kind") or ERROR_KIND_LOAD
            if self._failed_during_phase is None and previous_phase not in (
                None,
                PHASE_ERROR,
            ):
                self._failed_during_phase = previous_phase
            self._error = _clean_text(event.get("error") or event.get("line") or "")
            self._error_kind = event.get("error_kind") or ERROR_KIND_LOAD
            self._error_at = at
        else:
            self._last_progress_at = at
            self._last_progress_phase = phase
        self._phase = phase
        self._last_log_at = at
        result = _copy_json(event)
        result["at"] = at
        return result

    def record_log_lines(
        self,
        lines: Any,
        *,
        now: float | None = None,
    ) -> list[dict[str, Any]]:
        """Observe multiple lines and return recognized phase events."""
        if lines is None:
            return []
        if isinstance(lines, (str, bytes, bytearray)):
            text = (
                bytes(lines).decode("utf-8", errors="replace")
                if isinstance(lines, (bytes, bytearray))
                else lines
            )
            items: Iterable[Any] = text.splitlines()
        else:
            items = lines
        events: list[dict[str, Any]] = []
        for item in items:
            if isinstance(item, (bytes, bytearray)):
                candidates = bytes(item).decode("utf-8", errors="replace").splitlines() or [""]
            else:
                candidates = str(item).splitlines() or [""]
            for candidate in candidates:
                event = self.record_log_line(candidate, now=now)
                if event is not None:
                    events.append(event)
        return events

    observe_log_line = record_log_line
    ingest_log_line = record_log_line
    observe_log_lines = record_log_lines
    ingest_log_lines = record_log_lines
    ingest_log = record_log_lines
    observe_logs = record_log_lines

    # -- health / liveness tracking ---------------------------------------

    def observe_health(
        self,
        state: Any = None,
        *,
        healthy: bool | None = None,
        status_code: int | None = None,
        reachable: bool | None = None,
        detail: Any = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Record a health/liveness observation without faking progress reset.

        Accepts an explicit state string, HTTP status code (positional or
        keyword), ``healthy`` bool, or ``reachable`` liveness bool.  Repeated
        identical polls update poll/time metadata only.
        """
        at = self._now(now)
        self._ensure_attempt(at)

        explicit: str | None = None
        raw_state = state
        if isinstance(raw_state, bool):
            if healthy is None:
                healthy = raw_state
            raw_state = None
        elif isinstance(raw_state, int) and not isinstance(raw_state, bool):
            if status_code is None:
                status_code = raw_state
            raw_state = None
        if isinstance(raw_state, str) and raw_state.strip():
            text = raw_state.strip().lower().replace("-", "_").replace(" ", "_")
            explicit = _HEALTH_SYNONYMS.get(text, re.sub(r"[^a-z0-9_]", "", text) or HEALTH_UNKNOWN)

        code: int | None = None
        if status_code is not None and not isinstance(status_code, bool):
            try:
                parsed_code = int(status_code)
            except (TypeError, ValueError):
                parsed_code = None
            if parsed_code is not None and 100 <= parsed_code <= 599:
                code = parsed_code

        resolved = explicit
        if resolved is None and code is not None:
            if 200 <= code < 300:
                resolved = HEALTH_HEALTHY
            elif code == 503:
                resolved = HEALTH_NOT_READY
            elif code >= 500:
                resolved = HEALTH_UNHEALTHY
            else:
                resolved = HEALTH_UNHEALTHY
        if resolved is None and healthy is not None:
            resolved = HEALTH_HEALTHY if healthy else HEALTH_UNHEALTHY
        if resolved is None and reachable is not None:
            resolved = HEALTH_ALIVE if reachable else HEALTH_UNREACHABLE
        if resolved is None:
            raise ValueError(
                "health observation requires state, status_code, healthy, or reachable"
            )

        old_state = self._health
        changed = resolved != old_state
        if changed:
            self._health = resolved
            self._health_changed_at = at
            self._health_transitions.append(
                {
                    "from": old_state,
                    "to": resolved,
                    "at": at,
                    "status_code": code,
                    "detail": _clean_text(detail) if detail is not None else None,
                }
            )
            if len(self._health_transitions) > self._max_health_transitions:
                self._health_transitions = self._health_transitions[
                    -self._max_health_transitions :
                ]
        self._health_polls += 1
        self._last_health_at = at
        self._health_status_code = code
        if detail is not None:
            self._health_detail = _clean_text(detail)
        # Deliberately does not touch last_progress_at, phase, phases_seen,
        # last_log_at, error state, process samples or attempt metadata.
        return self.snapshot()

    record_health = observe_health
    update_health = observe_health

    def note_liveness(
        self,
        reachable: bool = True,
        *,
        detail: Any = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Record a liveness/TCP reachability observation (never progress)."""
        return self.observe_health(
            reachable=bool(reachable), detail=detail, now=now
        )

    # -- process sampling --------------------------------------------------

    def sample_process(
        self,
        pid: Any = None,
        *,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Sample RSS/HWM/optional IO via ``process_probe`` (observed only)."""
        at = self._now(now)
        self._ensure_attempt(at)
        target = pid if pid is not None else self._pid
        sampled: Any
        if target is None:
            sampled = {
                "pid": None,
                "available": False,
                "memory_available": False,
                "io_available": False,
                "rss_bytes": None,
                "hwm_bytes": None,
                "read_bytes": None,
                "write_bytes": None,
                "error": "pid unavailable",
                "io_error": None,
            }
        else:
            try:
                sampled = self._process_sampler(target)
            except Exception as exc:  # noqa: BLE001 - probe failure is data
                sampled = {
                    "pid": target,
                    "available": False,
                    "memory_available": False,
                    "io_available": False,
                    "rss_bytes": None,
                    "hwm_bytes": None,
                    "read_bytes": None,
                    "write_bytes": None,
                    "error": f"{type(exc).__name__}: {exc}"[:200],
                    "io_error": None,
                }
        self._process = self._normalize_sample(sampled, target, at)
        self._last_sample_at = at
        return _copy_json(self._process)

    @staticmethod
    def _normalize_sample(
        sampled: Any,
        target_pid: Any,
        at: float,
    ) -> dict[str, Any]:
        if isinstance(sampled, Mapping):
            mapping = sampled
        elif isinstance(sampled, (tuple, list)) and len(sampled) >= 2:
            mapping = {
                "rss_bytes": sampled[0],
                "hwm_bytes": sampled[1],
                "read_bytes": sampled[2] if len(sampled) > 2 else None,
                "write_bytes": sampled[3] if len(sampled) > 3 else None,
            }
        elif sampled is None:
            mapping = {}
        else:
            mapping = {"error": f"invalid process sample: {type(sampled).__name__}"}
        rss = _int_or_none(
            mapping.get("rss_bytes", mapping.get("rss", mapping.get("working_set_bytes")))
        )
        hwm = _int_or_none(
            mapping.get(
                "hwm_bytes",
                mapping.get(
                    "peak_rss_bytes",
                    mapping.get("hwm", mapping.get("peak_working_set_bytes")),
                ),
            )
        )
        read = _int_or_none(mapping.get("read_bytes", mapping.get("read")))
        write = _int_or_none(mapping.get("write_bytes", mapping.get("write")))
        memory_available = mapping.get("memory_available")
        io_available = mapping.get("io_available")
        if not isinstance(memory_available, bool):
            memory_available = rss is not None or hwm is not None
        if not isinstance(io_available, bool):
            io_available = read is not None or write is not None
        available = mapping.get("available")
        if not isinstance(available, bool):
            available = memory_available or io_available
        error = mapping.get("error")
        io_error = mapping.get("io_error")
        seen_pid = mapping.get("pid")
        if seen_pid is None:
            seen_pid = target_pid
        elif isinstance(seen_pid, bool) or not isinstance(seen_pid, int):
            seen_pid = _int_or_none(seen_pid)
        platform_name = mapping.get("platform")
        return {
            "pid": seen_pid,
            "platform": str(platform_name) if platform_name is not None else None,
            "available": bool(available),
            "memory_available": bool(memory_available),
            "io_available": bool(io_available),
            "rss_bytes": rss,
            "hwm_bytes": hwm,
            "read_bytes": read,
            "write_bytes": write,
            "error": str(error) if error is not None else None,
            "io_error": str(io_error) if io_error is not None else None,
            "sampled_at": at,
        }

    # -- projections -------------------------------------------------------

    def _attempt_summary(self) -> dict[str, Any]:
        metadata = _copy_json(self._attempt_metadata)
        process = _copy_json(self._process) if self._process is not None else None
        return {
            "attempt": self._attempt,
            "deployment_id": metadata.get("deployment_id"),
            "request_id": metadata.get("request_id"),
            "model": metadata.get("model") or metadata.get("model_id"),
            "model_path": metadata.get("model_path"),
            "pid": self._pid,
            "metadata": metadata,
            "attempt_metadata": _copy_json(metadata),
            "started_at": self._started_at,
            "phase": self._phase,
            "log_phase": self._phase,
            "last_log_at": self._last_log_at,
            "phases_seen": list(self._phases_seen),
            "phase_metadata": _copy_json(self._phase_metadata),
            "last_progress_at": self._last_progress_at,
            "last_progress_phase": self._last_progress_phase,
            "health": self._health,
            "health_state": self._health,
            "health_detail": self._health_detail,
            "health_status_code": self._health_status_code,
            "health_polls": self._health_polls,
            "last_health_at": self._last_health_at,
            "health_observed_at": self._last_health_at,
            "health_changed_at": self._health_changed_at,
            "health_transitions": _copy_json(self._health_transitions),
            "process": process,
            "rss_bytes": process.get("rss_bytes") if process else None,
            "hwm_bytes": process.get("hwm_bytes") if process else None,
            "read_bytes": process.get("read_bytes") if process else None,
            "write_bytes": process.get("write_bytes") if process else None,
            "last_sample_at": self._last_sample_at,
            "error": self._error,
            "error_kind": self._error_kind,
            "error_at": self._error_at,
            "failed_during_phase": self._failed_during_phase,
        }

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of observed load progress."""
        summary = self._attempt_summary()
        elapsed: float | None = None
        if self._started_at is not None:
            elapsed = round(max(0.0, self._now() - self._started_at), 3)
        attempts: list[dict[str, Any]] = [
            _copy_json(item) for item in self._archived_attempts
        ]
        if self._attempt is not None:
            attempts.append(summary)
            if len(attempts) > self._max_attempts:
                attempts = attempts[-self._max_attempts :]
        result = {
            "schema_version": 1,
            **summary,
            "elapsed_s": elapsed,
            "attempts": attempts,
        }
        return _copy_json(result)

    to_dict = snapshot
    as_dict = snapshot

    # -- read-only properties ---------------------------------------------

    @property
    def attempt(self) -> int | str | None:
        return self._attempt

    @property
    def phase(self) -> str | None:
        return self._phase

    @property
    def log_phase(self) -> str | None:
        return self._phase

    @property
    def phases_seen(self) -> list[str]:
        return list(self._phases_seen)

    @property
    def last_log_at(self) -> float | None:
        return self._last_log_at

    @property
    def last_progress_at(self) -> float | None:
        return self._last_progress_at

    @property
    def health(self) -> str:
        return self._health

    @property
    def health_state(self) -> str:
        return self._health

    @property
    def process(self) -> dict[str, Any] | None:
        return _copy_json(self._process) if self._process is not None else None

    @property
    def rss_bytes(self) -> int | None:
        return self._process.get("rss_bytes") if self._process else None

    @property
    def hwm_bytes(self) -> int | None:
        return self._process.get("hwm_bytes") if self._process else None

    @property
    def read_bytes(self) -> int | None:
        return self._process.get("read_bytes") if self._process else None

    @property
    def write_bytes(self) -> int | None:
        return self._process.get("write_bytes") if self._process else None

    @property
    def metadata(self) -> dict[str, Any]:
        return _copy_json(self._attempt_metadata)

    @property
    def attempts(self) -> list[dict[str, Any]]:
        attempts: list[dict[str, Any]] = [
            _copy_json(item) for item in self._archived_attempts
        ]
        if self._attempt is not None:
            attempts.append(self._attempt_summary())
        return attempts


__all__ = [
    "ERROR_KINDS",
    "ERROR_KIND_ALLOCATION",
    "ERROR_KIND_LOAD",
    "HEALTH_ALIVE",
    "HEALTH_FAILED",
    "HEALTH_HEALTHY",
    "HEALTH_NOT_READY",
    "HEALTH_STATES",
    "HEALTH_UNHEALTHY",
    "HEALTH_UNKNOWN",
    "HEALTH_UNREACHABLE",
    "LOG_PHASES",
    "PHASES",
    "PHASE_CONTEXT_INIT",
    "PHASE_ERROR",
    "PHASE_LISTENING",
    "PHASE_METADATA",
    "PHASE_MODEL_LOADED",
    "PHASE_OFFLOAD",
    "PHASE_RPC_BUFFERS",
    "PHASE_TENSORS_START",
    "LoadProgressTracker",
    "classify_log_line",
    "parse_line",
    "parse_log_line",
    "parse_log_lines",
]
