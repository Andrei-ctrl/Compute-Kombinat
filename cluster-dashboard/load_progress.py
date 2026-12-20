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

import inspect
import math
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Iterable, Mapping

import load_lifecycle as _load_lifecycle
import load_stall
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
    if isinstance(value, Path):
        # Keep artifact paths portable in API snapshots.  ``str(Path(...))``
        # uses the host separator on Windows, while dashboard consumers expect
        # stable POSIX-style paths in persisted evidence.
        return value.as_posix()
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

        self._metrics: dict[str, Any] = {
            "bytes_completed": None,
            "bytes_total": None,
            "buffers_completed": None,
            "buffers_total": None,
            "source": None,
            "updated_at": None,
            "progress_at": None,
        }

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
        self._metrics = {
            "bytes_completed": None,
            "bytes_total": None,
            "buffers_completed": None,
            "buffers_total": None,
            "source": None,
            "updated_at": None,
            "progress_at": None,
        }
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

    # -- explicit progress / stage / metrics observations -----------------

    def note_progress(
        self,
        *,
        phase: str | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Record an observed lifecycle stage/log progress event."""
        at = self._now(now)
        self._ensure_attempt(at)
        self._last_progress_at = at
        if phase is not None:
            self._last_progress_phase = str(phase)
        return self.snapshot()

    def set_pid(self, pid: Any) -> None:
        parsed = self._coerce_pid(pid)
        if parsed is None:
            return
        self._pid = parsed
        self._attempt_metadata["pid"] = parsed

    def observe_metrics(
        self,
        *,
        bytes_completed: Any = None,
        bytes_total: Any = None,
        buffers_completed: Any = None,
        buffers_total: Any = None,
        source: Any = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Record optional observed transfer/buffer counters (null when absent)."""
        at = self._now(now)
        self._ensure_attempt(at)
        updated_progress = False

        def _update(key: str, value: Any, total_key: str | None = None) -> None:
            nonlocal updated_progress
            if value is None:
                return
            parsed = _int_or_none(value)
            if parsed is None:
                return
            previous = self._metrics.get(key)
            self._metrics[key] = parsed
            if previous is None or parsed != previous:
                updated_progress = True

        _update("bytes_completed", bytes_completed)
        _update("bytes_total", bytes_total)
        _update("buffers_completed", buffers_completed)
        _update("buffers_total", buffers_total)
        if source is not None:
            self._metrics["source"] = _clean_text(source)[:200]
        self._metrics["updated_at"] = at
        if updated_progress:
            self._metrics["progress_at"] = at
            self._last_progress_at = at
        return _copy_json(self._metrics)

    @property
    def metrics(self) -> dict[str, Any]:
        return _copy_json(self._metrics)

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
        process_state = mapping.get(
            "process_state", mapping.get("state", mapping.get("proc_state"))
        )
        if process_state is not None:
            process_state = str(process_state).strip()[:32] or None
        disk_io_stalled = mapping.get("disk_io_stalled", mapping.get("io_stalled"))
        if not isinstance(disk_io_stalled, bool):
            disk_io_stalled = None
        cpu_time = mapping.get("cpu_time_s", mapping.get("cpu_time"))
        cpu_time_s = None
        if isinstance(cpu_time, (int, float)) and not isinstance(cpu_time, bool) and math.isfinite(float(cpu_time)):
            cpu_time_s = float(cpu_time)
        cpu_percent = mapping.get("cpu_percent")
        if not isinstance(cpu_percent, (int, float)) or isinstance(cpu_percent, bool) or not math.isfinite(float(cpu_percent)):
            cpu_percent = None
        else:
            cpu_percent = float(cpu_percent)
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
            "process_state": process_state,
            "disk_io_stalled": disk_io_stalled,
            "cpu_time_s": cpu_time_s,
            "cpu_percent": cpu_percent,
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


def _bytes_to_mib(value: Any) -> float | None:
    parsed = _int_or_none(value)
    if parsed is None:
        return None
    return round(float(parsed) / (1024.0 * 1024.0), 3)


def _first_number_from_mappings(
    mappings: list[tuple[str, Mapping[str, Any]]],
    keys: Iterable[str],
) -> tuple[float | None, str | None]:
    for label, mapping in mappings:
        for key in keys:
            if key not in mapping:
                continue
            raw = mapping.get(key)
            if isinstance(raw, bool) or raw is None:
                continue
            try:
                number = float(raw)
            except (TypeError, ValueError):
                continue
            if math.isfinite(number) and number >= 0:
                return number, f"{label}.{key}" if label != "row" else key
    return None, None


def extract_worker_telemetry(
    row: Mapping[str, Any] | None,
    *,
    threshold_mib: float | None = None,
) -> dict[str, Any]:
    """Extract observed per-worker RSS / pressure / reachability from a row."""
    if not isinstance(row, Mapping):
        return {
            "worker_rss_mib": None,
            "worker_rss_source": None,
            "memory_pressure": None,
            "reachable": None,
            "probe_state": None,
            "telemetry_observed": False,
            "observed_at": None,
            "sources": {},
        }
    mappings: list[tuple[str, Mapping[str, Any]]] = [("row", row)]
    for key in (
        "memory_contract",
        "memory",
        "resources",
        "metrics",
        "telemetry",
        "worker",
        "device_state",
    ):
        nested = row.get(key)
        if isinstance(nested, Mapping):
            mappings.append((key, nested))
            for subkey in ("memory_contract", "resources", "metrics", "memory"):
                sub = nested.get(subkey)
                if isinstance(sub, Mapping):
                    mappings.append((f"{key}.{subkey}", sub))
    rss_mib, rss_source = _first_number_from_mappings(
        mappings,
        ("worker_rss_mib", "worker_rss", "rss_mib"),
    )
    if rss_mib is None:
        rss_bytes_value, rss_bytes_source = _first_number_from_mappings(
            mappings,
            ("worker_rss_bytes", "rss_bytes"),
        )
        if rss_bytes_value is not None:
            rss_mib = round(rss_bytes_value / (1024.0 * 1024.0), 3)
            rss_source = f"{rss_bytes_source} (converted bytes->MiB)"
    alloc_mib, alloc_source = _first_number_from_mappings(
        mappings,
        ("allocatable_memory_mib", "allocatable_memory", "allocatable_mib"),
    )

    memory_pressure: dict[str, Any] | None = None
    explicit_pressure = row.get("memory_pressure")
    if isinstance(explicit_pressure, Mapping):
        memory_pressure = load_stall._mapping_triggered(explicit_pressure)
        if memory_pressure is not None:
            memory_pressure.setdefault("source", "worker_memory_pressure")
    elif isinstance(explicit_pressure, bool):
        memory_pressure = {
            "observed": True,
            "triggered": explicit_pressure,
            "source": "worker_memory_pressure",
            "reason": row.get("memory_pressure_reason")
            or ("memory pressure observed" if explicit_pressure else None),
        }
    if memory_pressure is None:
        code_text = " ".join(
            str(row.get(key) or "")
            for key in ("exclusion_code", "last_failure_code", "code", "state")
        ).lower()
        if "memory_pressure" in code_text or "oom" in code_text or "lmkd" in code_text:
            memory_pressure = {
                "observed": True,
                "triggered": True,
                "source": "worker_exclusion_code",
                "code": row.get("exclusion_code")
                or row.get("last_failure_code")
                or row.get("code"),
                "reason": row.get("exclusion_reason")
                or row.get("last_failure_reason")
                or row.get("reason"),
            }
    if memory_pressure is None and threshold_mib is not None and alloc_mib is not None:
        threshold_value = float(threshold_mib)
        memory_pressure = {
            "observed": True,
            "triggered": bool(alloc_mib < threshold_value),
            "allocatable_memory_mib": alloc_mib,
            "threshold_mib": threshold_value,
            "source": f"worker_telemetry_threshold:{alloc_source}",
            "reason": (
                f"allocatable memory {alloc_mib:g} MiB below threshold "
                f"{threshold_value:g} MiB"
                if alloc_mib < threshold_value
                else f"allocatable memory {alloc_mib:g} MiB at/above threshold "
                f"{threshold_value:g} MiB"
            ),
        }
    elif (
        memory_pressure is not None
        and memory_pressure.get("allocatable_memory_mib") is None
        and alloc_mib is not None
    ):
        memory_pressure["allocatable_memory_mib"] = alloc_mib
        if memory_pressure.get("threshold_mib") is None and threshold_mib is not None:
            memory_pressure["threshold_mib"] = float(threshold_mib)

    reachable: bool | None = None
    if isinstance(row.get("reachable"), bool):
        reachable = bool(row.get("reachable"))
    elif isinstance(row.get("online"), bool):
        reachable = bool(row.get("online"))
    elif isinstance(row.get("worker"), str) and row.get("worker").strip().lower() in {"up", "down"}:
        reachable = row.get("worker").strip().lower() == "up"
    probe_state_raw = row.get("probe_state") or row.get("worker_state") or row.get("probe_status")
    if probe_state_raw is None:
        if isinstance(row.get("worker"), str) and row.get("worker").strip().lower() in {"up", "down"}:
            probe_state_raw = row.get("worker")
        elif isinstance(row.get("online"), bool):
            probe_state_raw = "online" if row.get("online") else "offline"
    probe_state = str(probe_state_raw).strip().lower() if probe_state_raw else None
    observed_at = row.get("observed_at") or row.get("memory_observed_at") or row.get("telemetry_observed_at")
    return _copy_json(
        {
            "worker_rss_mib": rss_mib,
            "worker_rss_source": rss_source,
            "memory_pressure": memory_pressure,
            "reachable": reachable,
            "probe_state": probe_state,
            "telemetry_observed": bool(
                rss_mib is not None
                or memory_pressure is not None
                or reachable is not None
                or probe_state is not None
                or alloc_mib is not None
            ),
            "observed_at": observed_at,
            "sources": {
                "worker_rss": rss_source,
                "allocatable_memory": alloc_source,
                "memory_pressure": (
                    memory_pressure.get("source") if isinstance(memory_pressure, Mapping) else None
                ),
            },
        }
    )


def _callable_positional_arity(fn: Callable[..., Any]) -> tuple[int, bool]:
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return 0, False
    required = 0
    has_varargs = False
    for parameter in signature.parameters.values():
        if parameter.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            if parameter.default is inspect.Parameter.empty:
                required += 1
        elif parameter.kind is inspect.Parameter.VAR_POSITIONAL:
            has_varargs = True
    return required, has_varargs


def _invoke_endpoint_aware(callback: Callable[..., Any], endpoints: list[str]) -> Any:
    """Invoke a socket sampler that may accept the endpoint list or no args."""
    required, has_varargs = _callable_positional_arity(callback)
    if required >= 1 or has_varargs:
        return callback(endpoints)
    # Common test/user idiom: lambda endpoints=None: ...
    try:
        signature = inspect.signature(callback)
        first = next(iter(signature.parameters.values()), None)
        if first is not None and first.name in {"endpoints", "rpc_endpoints", "endpoint_list"}:
            return callback(endpoints)
    except (TypeError, ValueError):
        pass
    return callback()


def _invoke_single_endpoint_provider(
    callback: Callable[..., Any], endpoint: str
) -> Any:
    """Invoke a telemetry provider with one endpoint string (or no args)."""
    required, has_varargs = _callable_positional_arity(callback)
    if required >= 1 or has_varargs:
        return callback(endpoint)
    try:
        signature = inspect.signature(callback)
        first = next(iter(signature.parameters.values()), None)
        if first is not None and first.name in {
            "endpoint",
            "rpc_endpoint",
            "ep",
            "endpoints",
        }:
            return callback(endpoint)
    except (TypeError, ValueError):
        pass
    return callback()


class LoadProgressMonitor:
    """Thread-safe live load-progress monitor with bounded snapshot serialization.

    Sampling only occurs from the explicit ``sample()`` / wait-tick paths.  State
    reads call ``diagnostic_snapshot()`` which performs no socket, process or
    network probing.
    """

    def __init__(
        self,
        *,
        clock: Callable[[], float] | None = None,
        process_sampler: Callable[..., Any] | None = None,
        socket_sampler: Callable[..., Any] | None = None,
        wait_clock: Callable[[], float] | None = None,
        sleep: Callable[[float], None] | None = None,
        socket_tracker: load_stall.EndpointSocketTracker | None = None,
        max_recent_logs: int = 50,
        config: Mapping[str, Any] | None = None,
        dashboard_provider: Callable[[], Any] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._clock = clock or time.time
        self._wait_clock = wait_clock or clock or time.monotonic
        self._sleep = sleep or time.sleep
        self._socket_sampler = socket_sampler or load_stall.sample_proc_net_sockets
        self._process_sampler = process_sampler
        self._tracker = LoadProgressTracker(
            clock=self._clock, process_sampler=process_sampler
        )
        self._socket_tracker = socket_tracker or load_stall.EndpointSocketTracker(
            clock=self._clock
        )
        self._max_recent_logs = max(1, int(max_recent_logs))
        self._dashboard_provider = dashboard_provider
        self._config = self._normalize_config(config)
        self._poll_interval_s = 0.4
        self._sample_interval_s = 1.0
        self._coordinator_provider: Callable[[], Any] | None = None
        self._worker_telemetry_provider: Callable[..., Any] | None = None
        self._wait_health_probe: Callable[..., Any] | None = None
        self._stop_reason: str | None = None
        self._telemetry_threshold_mib: float | None = None
        self._stall_trigger: dict[str, Any] | None = None
        self._reset_state_locked()
        self._tracker = LoadProgressTracker(
            clock=self._clock, process_sampler=process_sampler
        )

    @staticmethod
    def _normalize_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
        raw = dict(config) if isinstance(config, Mapping) else {}
        timeout = raw.get("inactivity_timeout_s", raw.get("load_inactivity_timeout_s"))
        if timeout is None:
            timeout = load_stall.load_inactivity_timeout_s()
        else:
            try:
                timeout = float(timeout)
            except (TypeError, ValueError):
                timeout = None
            if timeout is None or not math.isfinite(timeout) or timeout <= 0:
                timeout = load_stall.load_inactivity_timeout_s()
        retries = raw.get("stall_replan_retries")
        if retries is None:
            retries = load_stall.stall_replan_retries()
        else:
            parsed = _int_or_none(retries)
            retries = (
                parsed
                if parsed is not None
                else load_stall.stall_replan_retries()
            )
        enabled = raw.get("stall_recovery_enabled")
        if enabled is None:
            enabled = load_stall.stall_recovery_enabled()
        elif not isinstance(enabled, bool):
            parsed_bool = load_stall._parse_bool(enabled)
            enabled = (
                parsed_bool
                if parsed_bool is not None
                else load_stall.stall_recovery_enabled()
            )
        return {
            "inactivity_timeout_s": float(timeout),
            "stall_replan_retries": int(retries),
            "stall_recovery_enabled": bool(enabled),
        }

    def _reset_state_locked(self) -> None:
        self._recent_logs: list[str] = []
        self._last_log_event: dict[str, Any] | None = None
        self._last_log_line: str | None = None
        self._last_log_line_at: float | None = None
        self._telemetry_threshold_mib: float | None = None
        self._load_started_at: float | None = None
        self._attempt_started_at: float | None = None
        self._finished_at: float | None = None
        self._status = "idle"
        self._active = False
        self._stage: str | None = None
        self._stage_message: str | None = None
        self._stage_started_at: float | None = None
        self._stage_history: list[dict[str, Any]] = []
        self._deployment_id: Any = None
        self._request_id: Any = None
        self._model: Any = None
        self._model_path: Any = None
        self._attempt: Any = None
        self._endpoints: list[str] = []
        self._endpoint_meta: dict[str, dict[str, Any]] = {}
        self._endpoint_socket_rows: dict[str, dict[str, Any]] = {}
        self._endpoint_activity: dict[str, float] = {}
        self._socket_sample_info: dict[str, Any] = {
            "available": False,
            "observed_at": None,
            "error": "not sampled",
            "sources": {},
            "source": None,
        }
        self._coordinator_state: dict[str, Any] = {}
        self._coordinator_sampled_at: float | None = None
        self._process_sample: dict[str, Any] | None = None
        self._previous_process_sample: dict[str, Any] | None = None
        self._activity: dict[str, float] = {}
        self._io_previous: dict[str, Any] | None = None
        self._cpu_previous: dict[str, Any] | None = None
        self._disk_io_observation: dict[str, Any] | None = None
        self._classification: dict[str, Any] | None = None
        self._classification_finalized = False
        self._last_sample_at: float | None = None
        self._last_eval_at: float | None = None
        self._dashboard_state: dict[str, Any] | None = None
        self._stall_trigger = None
        self._stall_diagnostics: dict[str, Any] | None = None
        self._failed_endpoint: str | None = None
        self._failure_category: str | None = None
        self._final_failure_category: str | None = None
        self._failed_phase: str | None = None
        self._last_progress_summary: dict[str, Any] | None = None
        self._retry_result: dict[str, Any] | None = None
        self._final_placement: dict[str, Any] | None = None
        self._excluded_endpoints: list[str] = []
        self._health_last_observation: dict[str, Any] | None = None
        self._stop_reason = None

    def _now(self, now: float | None = None) -> float:
        return float(now if now is not None else self._clock())

    # -- configuration / callbacks ---------------------------------------

    @property
    def config(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._config)

    def configure_wait(
        self,
        *,
        coordinator_provider: Callable[[], Any] | None = None,
        worker_telemetry_provider: Callable[..., Any] | None = None,
        wait_health_probe: Callable[..., Any] | None = None,
        poll_interval_s: float | None = None,
        sample_interval_s: float | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if coordinator_provider is not None:
                self._coordinator_provider = coordinator_provider
            if worker_telemetry_provider is not None:
                self._worker_telemetry_provider = worker_telemetry_provider
            if wait_health_probe is not None:
                self._wait_health_probe = wait_health_probe
            if poll_interval_s is not None:
                try:
                    value = float(poll_interval_s)
                except (TypeError, ValueError):
                    value = 0.0
                if math.isfinite(value) and value > 0:
                    self._poll_interval_s = min(5.0, max(0.05, value))
            if sample_interval_s is not None:
                try:
                    value = float(sample_interval_s)
                except (TypeError, ValueError):
                    value = -1.0
                if math.isfinite(value) and value >= 0:
                    self._sample_interval_s = min(30.0, value)
            if isinstance(config, Mapping):
                merged = dict(self._config)
                merged.update(dict(config))
                self._config = self._normalize_config(merged)
            self._stop_reason = None
            self._stall_trigger = None
            return dict(self._config)

    # -- lifecycle ---------------------------------------------------------

    def begin_load(
        self,
        *,
        deployment_id: Any = None,
        request_id: Any = None,
        model: Any = None,
        model_path: Any = None,
        metadata: Mapping[str, Any] | None = None,
        started_at: float | None = None,
        now: float | None = None,
        stage: str | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        at = float(started_at) if started_at is not None else self._now(now)
        with self._lock:
            if isinstance(config, Mapping):
                self._config = self._normalize_config(config)
            self._reset_state_locked()
            self._tracker = LoadProgressTracker(
                clock=self._clock, process_sampler=self._process_sampler
            )
            self._socket_tracker = load_stall.EndpointSocketTracker(clock=self._clock)
            meta: dict[str, Any] = {}
            if isinstance(metadata, Mapping):
                meta.update(_copy_json(dict(metadata)))
            for key, value in (
                ("deployment_id", deployment_id),
                ("request_id", request_id),
                ("model", model),
                ("model_path", model_path),
            ):
                if value is not None:
                    meta[key] = _copy_json(value)
            self._deployment_id = deployment_id
            self._request_id = request_id
            self._model = model
            self._model_path = model_path
            self._load_started_at = at
            self._attempt_started_at = at
            self._active = True
            self._status = "running"
            self._attempt = 1
            self._stage = str(stage).strip().upper() if stage else None
            self._stage_started_at = at
            self._tracker.begin_attempt(
                attempt=1,
                started_at=at,
                metadata=meta,
                deployment_id=deployment_id,
                request_id=request_id,
                model=model,
                model_path=model_path,
                now=at,
            )
            if self._stage:
                self._activity["stage"] = at
            return self._snapshot_locked(at)

    def begin_attempt(
        self,
        *,
        attempt: int | str,
        started_at: float | None = None,
        now: float | None = None,
        metadata: Mapping[str, Any] | None = None,
        stage: str | None = None,
        deployment_id: Any = None,
        request_id: Any = None,
        model: Any = None,
        model_path: Any = None,
        pid: Any = None,
    ) -> dict[str, Any]:
        at = float(started_at) if started_at is not None else self._now(now)
        with self._lock:
            current_attempt = self._tracker.attempt
            if (
                current_attempt == attempt
                and self._active
                and self._last_sample_at is None
            ):
                # Initial begin_load already opened this attempt.
                self._attempt_started_at = at
                if isinstance(metadata, Mapping):
                    self._tracker.update_attempt_metadata(metadata, now=at)
                if stage:
                    self._set_stage_locked(stage, None, at)
                return self._snapshot_locked(at)
            self._attempt_started_at = at
            self._finished_at = None
            self._active = True
            self._status = "running"
            self._endpoint_socket_rows = {}
            self._endpoint_activity = {}
            self._socket_sample_info = {
                "available": False,
                "observed_at": None,
                "error": "not sampled",
                "sources": {},
                "source": None,
            }
            self._coordinator_state = {}
            self._coordinator_sampled_at = None
            self._process_sample = None
            self._previous_process_sample = None
            self._activity = {}
            self._io_previous = None
            self._cpu_previous = None
            self._disk_io_observation = None
            self._last_sample_at = None
            self._classification = None
            self._classification_finalized = False
            self._stop_reason = None
            self._stall_trigger = None
            self._dashboard_state = None
            self._socket_tracker = load_stall.EndpointSocketTracker(clock=self._clock)
            self._tracker.begin_attempt(
                attempt=attempt,
                started_at=at,
                metadata=metadata,
                deployment_id=deployment_id,
                request_id=request_id,
                model=model,
                model_path=model_path,
                pid=pid,
                now=at,
            )
            if pid is not None:
                self._tracker.set_pid(pid)
            if stage:
                self._set_stage_locked(stage, None, at)
            else:
                self._activity["stage"] = at
            return self._snapshot_locked(at)

    def _set_stage_locked(self, stage: str, message: str | None, at: float) -> None:
        normalized = str(stage or "").strip().upper() or None
        if normalized is None:
            return
        previous = self._stage
        if normalized != previous:
            self._stage = normalized
            self._stage_started_at = at
            self._activity["stage"] = at
            if normalized not in {
                _load_lifecycle.STAGE_FAILED,
                _load_lifecycle.STAGE_CANCELLED,
            }:
                self._tracker.note_progress(phase=normalized, now=at)
            self._stage_history.append(
                {
                    "from": previous,
                    "to": normalized,
                    "at": at,
                    "message": _clean_text(message) if message is not None else None,
                }
            )
            if len(self._stage_history) > 64:
                self._stage_history = self._stage_history[-64:]
        if message is not None:
            self._stage_message = _clean_text(message)

    def set_stage(
        self,
        stage: str,
        message: str | None = None,
        *,
        now: float | None = None,
    ) -> dict[str, Any]:
        at = self._now(now)
        with self._lock:
            self._set_stage_locked(stage, message, at)
            return self._snapshot_locked(at)

    def set_pid(self, pid: Any) -> None:
        with self._lock:
            self._tracker.set_pid(pid)

    def record_log_line(self, line: Any, *, now: float | None = None) -> dict[str, Any] | None:
        text_value = _clean_text(line) if line is not None else ""
        if not text_value:
            return None
        at = self._now(now)
        with self._lock:
            self._recent_logs.append(text_value[:2000])
            if len(self._recent_logs) > self._max_recent_logs:
                self._recent_logs = self._recent_logs[-self._max_recent_logs :]
            self._last_log_line = text_value[:2000]
            self._last_log_line_at = at
            self._activity["loader_log"] = at
            event = self._tracker.record_log_line(line, now=at)
            if event is not None:
                self._last_log_event = {**event, "at": at, "recognized": True}
            else:
                self._last_log_event = {
                    "phase": None,
                    "line": text_value[:2000],
                    "at": at,
                    "is_error": False,
                    "error_kind": None,
                    "severity": "info",
                    "progress": False,
                    "error": None,
                    "recognized": False,
                }
            return event

    def note_log_line(self, line: Any, *, now: float | None = None) -> dict[str, Any] | None:
        return self.record_log_line(line, now=now)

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
        at = self._now(now)
        with self._lock:
            try:
                result = self._tracker.observe_health(
                    state,
                    healthy=healthy,
                    status_code=status_code,
                    reachable=reachable,
                    detail=detail,
                    now=at,
                )
            except ValueError:
                result = self._tracker.snapshot()
            self._health_last_observation = {
                "state": result.get("health"),
                "status_code": result.get("health_status_code"),
                "observed_at": result.get("last_health_at"),
                "detail": result.get("health_detail"),
                "polls": result.get("health_polls"),
            }
            return result

    def observe_metrics(
        self,
        *,
        bytes_completed: Any = None,
        bytes_total: Any = None,
        buffers_completed: Any = None,
        buffers_total: Any = None,
        source: Any = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        at = self._now(now)
        with self._lock:
            previous = self._tracker.metrics
            updated = self._tracker.observe_metrics(
                bytes_completed=bytes_completed,
                bytes_total=bytes_total,
                buffers_completed=buffers_completed,
                buffers_total=buffers_total,
                source=source,
                now=at,
            )
            if updated.get("progress_at") != previous.get("progress_at"):
                if bytes_completed is not None or bytes_total is not None:
                    self._activity["transfer"] = at
                if buffers_completed is not None or buffers_total is not None:
                    self._activity["buffers"] = at
            return updated

    def observe_transfer_progress(
        self,
        *,
        bytes_completed: Any = None,
        bytes_total: Any = None,
        buffers_completed: Any = None,
        buffers_total: Any = None,
        source: Any = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        return self.observe_metrics(
            bytes_completed=bytes_completed,
            bytes_total=bytes_total,
            buffers_completed=buffers_completed,
            buffers_total=buffers_total,
            source=source,
            now=now,
        )

    # -- endpoints / telemetry --------------------------------------------

    def update_endpoints(
        self,
        endpoints: Iterable[Any] | None,
        device_rows: Iterable[Mapping[str, Any]] | None = None,
        *,
        worker_telemetry_provider: Callable[..., Any] | None = None,
        threshold_mib: float | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        at = self._now(now)
        normalized: list[str] = []
        seen: set[str] = set()
        for raw in endpoints or ():
            endpoint = load_stall.normalize_endpoint(raw)
            if not endpoint or endpoint in seen:
                continue
            seen.add(endpoint)
            normalized.append(endpoint)
        provider = worker_telemetry_provider or self._worker_telemetry_provider
        rows_by_identity: dict[str, dict[str, Any]] = {}
        for row in device_rows or ():
            if isinstance(row, Mapping):
                endpoint = str(row.get("endpoint") or "").strip()
                if endpoint:
                    rows_by_identity.setdefault(load_stall.normalize_endpoint(endpoint), {}).update(
                        dict(row)
                    )
        meta: dict[str, dict[str, Any]] = {}
        for endpoint in normalized:
            row = dict(rows_by_identity.get(endpoint, {}))
            if provider is not None:
                try:
                    provided = _invoke_single_endpoint_provider(provider, endpoint)
                    if isinstance(provided, Mapping):
                        row.update(dict(provided))
                except Exception:  # noqa: BLE001 - telemetry providers are optional
                    pass
            row.setdefault("endpoint", endpoint)
            meta[endpoint] = extract_worker_telemetry(
                row, threshold_mib=threshold_mib
            )
        with self._lock:
            if threshold_mib is not None:
                try:
                    parsed_threshold = float(threshold_mib)
                    if math.isfinite(parsed_threshold) and parsed_threshold > 0:
                        self._telemetry_threshold_mib = parsed_threshold
                except (TypeError, ValueError):
                    pass
            existing_rows = dict(self._endpoint_socket_rows)
            self._endpoints = normalized
            self._endpoint_meta = meta
            self._endpoint_socket_rows = {
                endpoint: existing_rows.get(endpoint, {})
                for endpoint in normalized
            }
            return self._snapshot_locked(at)

    # -- sampling ----------------------------------------------------------

    @staticmethod
    def _invoke_socket_sampler(
        sampler: Callable[..., Any], endpoints: list[str]
    ) -> Any:
        if sampler is load_stall.sample_proc_net_sockets:
            return sampler()
        return _invoke_endpoint_aware(sampler, endpoints)

    def _populate_worker_telemetry_locked(
        self,
        provider: Callable[..., Any] | None,
        threshold_mib: float | None,
    ) -> None:
        if provider is None and not self._endpoints:
            return
        for endpoint in self._endpoints:
            existing_row = dict(self._endpoint_meta.get(endpoint) or {})
            # Keep previously extracted worker fields if provider gives no new data.
            self._endpoint_meta.setdefault(endpoint, existing_row)

    def sample(
        self,
        now: float | None = None,
        *,
        coordinator_state: Mapping[str, Any] | None = None,
        dashboard_state: Mapping[str, Any] | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        at = self._now(now)
        with self._lock:
            endpoints = list(self._endpoints)
            provider = self._worker_telemetry_provider
            coordinator_provider = self._coordinator_provider
            configured_coordinator = (
                dict(self._coordinator_state) if self._coordinator_state else {}
            )
        # Provider calls happen outside the monitor lock so UI state snapshots
        # can never block behind slow telemetry callbacks.
        if coordinator_state is not None and isinstance(coordinator_state, Mapping):
            resolved_coordinator = dict(coordinator_state)
        elif coordinator_provider is not None:
            try:
                provided_coordinator = coordinator_provider()
                resolved_coordinator = (
                    dict(provided_coordinator)
                    if isinstance(provided_coordinator, Mapping)
                    else configured_coordinator
                )
            except Exception as exc:  # noqa: BLE001
                resolved_coordinator = dict(configured_coordinator)
                resolved_coordinator.setdefault(
                    "provider_error", f"{type(exc).__name__}: {exc}"[:200]
                )
        else:
            resolved_coordinator = configured_coordinator
        telemetry_rows: dict[str, dict[str, Any]] = {}
        if provider is not None:
            for endpoint in endpoints:
                try:
                    provided = _invoke_single_endpoint_provider(provider, endpoint)
                except Exception:  # noqa: BLE001
                    provided = None
                if isinstance(provided, Mapping):
                    telemetry_rows[endpoint] = dict(provided)
        if dashboard_state is None and self._dashboard_provider is not None:
            try:
                provided_dashboard = self._dashboard_provider()
                if isinstance(provided_dashboard, Mapping):
                    dashboard_state = dict(provided_dashboard)
            except Exception:  # noqa: BLE001
                dashboard_state = None

        with self._lock:
            if self._endpoints:
                self._endpoints = list(self._endpoints)
            # Update coordinator observation.
            if resolved_coordinator:
                self._coordinator_state = (
                    _copy_json(resolved_coordinator)
                    if isinstance(resolved_coordinator, Mapping)
                    else dict(self._coordinator_state)
                )
                pid = resolved_coordinator.get("pid")
                if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0:
                    self._tracker.set_pid(pid)
            coordinator = dict(self._coordinator_state or {})
            target_pid = coordinator.get("pid")
            if not (
                isinstance(target_pid, int)
                and not isinstance(target_pid, bool)
                and target_pid > 0
            ):
                meta_pid = self._tracker.metadata.get("pid")
                target_pid = meta_pid if isinstance(meta_pid, int) and meta_pid > 0 else None
            previous_process = self._process_sample
            process_sample = self._tracker.sample_process(target_pid, now=at)
            self._previous_process_sample = (
                dict(previous_process) if isinstance(previous_process, Mapping) else None
            )
            self._process_sample = dict(process_sample) if isinstance(process_sample, Mapping) else None
            self._coordinator_sampled_at = at

            # Worker telemetry updates from provider.
            for endpoint, provided in telemetry_rows.items():
                normalized = load_stall.normalize_endpoint(endpoint)
                if normalized not in self._endpoint_meta:
                    continue
                existing = dict(self._endpoint_meta.get(normalized) or {})
                merged = extract_worker_telemetry(
                    provided, threshold_mib=self._telemetry_threshold_mib
                )
                # Keep prior non-null observed fields if provider omits them.
                for key, value in merged.items():
                    if key == "sources" and isinstance(value, Mapping):
                        combined = dict(existing.get("sources") or {})
                        combined.update(dict(value))
                        existing[key] = combined
                    elif value is not None:
                        existing[key] = value
                self._endpoint_meta[normalized] = existing

            # Process IO / CPU activity and disk evidence.
            if isinstance(process_sample, Mapping):
                prev = previous_process if isinstance(previous_process, Mapping) else None
                read_bytes = _int_or_none(process_sample.get("read_bytes"))
                write_bytes = _int_or_none(process_sample.get("write_bytes"))
                if prev is not None:
                    prev_read = _int_or_none(prev.get("read_bytes"))
                    prev_write = _int_or_none(prev.get("write_bytes"))
                    if (
                        read_bytes is not None
                        and prev_read is not None
                        and read_bytes > prev_read
                    ) or (
                        write_bytes is not None
                        and prev_write is not None
                        and write_bytes > prev_write
                    ):
                        self._activity["process_io"] = at
                self._io_previous = {
                    "read_bytes": read_bytes,
                    "write_bytes": write_bytes,
                    "at": at,
                }
                cpu_time = process_sample.get("cpu_time_s")
                cpu_percent = process_sample.get("cpu_percent")
                if prev is not None:
                    prev_cpu_time = prev.get("cpu_time_s")
                    if (
                        isinstance(cpu_time, (int, float))
                        and isinstance(prev_cpu_time, (int, float))
                        and cpu_time > prev_cpu_time
                    ):
                        self._activity["cpu"] = at
                if (
                    isinstance(cpu_percent, (int, float))
                    and cpu_percent > 0
                    and process_sample.get("cpu_percent") is not None
                ):
                    self._activity["cpu"] = at
                self._cpu_previous = {
                    "cpu_time_s": cpu_time,
                    "cpu_percent": cpu_percent,
                    "at": at,
                }
                process_state = process_sample.get("process_state")
                disk_stalled = process_sample.get("disk_io_stalled")
                if process_state is not None or disk_stalled is not None:
                    state_text = str(process_state or "").strip().upper()
                    stalled = bool(
                        disk_stalled is True or state_text.startswith("D")
                    )
                    self._disk_io_observation = {
                        "observed": True,
                        "stalled": stalled,
                        "process_state": state_text or None,
                        "pid": target_pid,
                        "source": "process_probe",
                        "at": at,
                        "reason": (
                            f"process state {state_text or 'unknown'}"
                            + (" indicates uninterruptible disk wait" if stalled and state_text.startswith("D") else "")
                        ),
                    }

            # Socket sample and per-endpoint mapping.
            socket_sample: Any = None
            socket_error: str | None = None
            try:
                socket_sample = self._invoke_socket_sampler(
                    self._socket_sampler, endpoints
                )
            except Exception as exc:  # noqa: BLE001 - sampler failures are data
                socket_sample = None
                socket_error = f"{type(exc).__name__}: {exc}"[:200]
            available = False
            sources: dict[str, Any] = {}
            if isinstance(socket_sample, Mapping):
                if isinstance(socket_sample.get("available"), bool):
                    available = bool(socket_sample.get("available"))
                else:
                    available = "sockets" in socket_sample
                if isinstance(socket_sample.get("sources"), Mapping):
                    sources = dict(socket_sample.get("sources") or {})
                if socket_error is None and socket_sample.get("error") is not None:
                    socket_error = str(socket_sample.get("error"))[:200]
            elif isinstance(socket_sample, (list, tuple)):
                available = True
            elif socket_sample is not None:
                socket_error = f"invalid socket sample: {type(socket_sample).__name__}"
            self._socket_sample_info = {
                "available": bool(available),
                "observed_at": at,
                "error": socket_error,
                "sources": _copy_json(sources),
                "source": (
                    str(socket_sample.get("source"))
                    if isinstance(socket_sample, Mapping) and socket_sample.get("source")
                    else (
                        "injected_sampler"
                        if self._socket_sampler is not load_stall.sample_proc_net_sockets
                        else "proc_net_tcp"
                    )
                ),
                "probe_cycles": int(self._socket_sample_info.get("probe_cycles") or 0) + 1,
            }
            for endpoint in endpoints:
                observation = load_stall.observe_endpoint_socket(
                    endpoint, socket_sample, now=at
                )
                row = self._socket_tracker.observe(endpoint, observation, now=at)
                self._endpoint_socket_rows[endpoint] = row
                activity_at = row.get("last_queue_activity_at")
                if isinstance(activity_at, (int, float)):
                    self._endpoint_activity[endpoint] = max(
                        float(activity_at),
                        float(self._endpoint_activity.get(endpoint) or 0.0),
                    )
                    self._activity["socket"] = max(
                        float(self._activity.get("socket") or 0.0),
                        float(activity_at),
                    )
            self._last_sample_at = at
            if dashboard_state is not None:
                self._dashboard_state = _copy_json(dict(dashboard_state))
            self._evaluate_classification_locked(at, store=True)
            return self._snapshot_locked(at)

    def _should_sample_locked(self, at: float, force: bool = False) -> bool:
        if force or self._last_sample_at is None:
            return True
        return (at - float(self._last_sample_at)) >= float(self._sample_interval_s)

    # -- wait-tick / stall trigger ----------------------------------------

    def note_cancel_requested(self, now: float | None = None) -> None:
        at = self._now(now)
        with self._lock:
            self._stop_reason = "cancelled"
            self._evaluate_classification_locked(
                at, store=True, overrides={"operator_cancelled": True, "cancel_reason": "Load cancelled by operator."}
            )

    def note_dashboard_snapshot(self, dashboard: Mapping[str, Any] | None) -> None:
        with self._lock:
            self._dashboard_state = (
                _copy_json(dict(dashboard)) if isinstance(dashboard, Mapping) else None
            )

    def on_wait_tick(
        self,
        now: float | None = None,
        *,
        coordinator_state: Mapping[str, Any] | None = None,
        dashboard_state: Mapping[str, Any] | None = None,
        force_sample: bool = False,
    ) -> str | None:
        at = self._now(now)
        with self._lock:
            should_sample = self._should_sample_locked(at, force=force_sample)
        if should_sample:
            self.sample(
                now=at,
                coordinator_state=coordinator_state,
                dashboard_state=dashboard_state,
                force=True,
            )
        with self._lock:
            classification = self._evaluate_classification_locked(at, store=True)
            category = str(classification.get("category") or "")
            evidence = classification.get("evidence") if isinstance(classification.get("evidence"), Mapping) else {}
            window_exceeded = bool(evidence.get("inactivity_window_exceeded"))
            if (
                category in load_stall.STALL_RECOVERY_CATEGORIES
                and (
                    window_exceeded
                    or category == load_stall.CATEGORY_COORDINATOR_FAILURE
                )
                and self._config.get("stall_recovery_enabled", True)
            ):
                self._stop_reason = "stalled"
                if self._stall_trigger is None:
                    self._stall_trigger = {
                        "classification": _copy_json(classification),
                        "diagnostics": self._snapshot_locked(at),
                        "at": at,
                    }
                return "stalled"
            return None

    def consume_stall_trigger(self) -> dict[str, Any] | None:
        with self._lock:
            if self._stall_trigger is None:
                return None
            trigger = _copy_json(self._stall_trigger)
            self._stall_trigger = None
            return trigger

    def capture_stall_diagnostics(self, now: float | None = None) -> dict[str, Any]:
        at = self._now(now)
        with self._lock:
            if self._stall_trigger is not None:
                snapshot = _copy_json(self._stall_trigger.get("diagnostics"))
                if isinstance(snapshot, Mapping):
                    snapshot["classification"] = _copy_json(
                        self._stall_trigger.get("classification")
                        or snapshot.get("classification")
                    )
            else:
                snapshot = self._snapshot_locked(at)
            self._stall_diagnostics = _copy_json(snapshot)
            if not self._failure_category and isinstance(snapshot, Mapping):
                classification = snapshot.get("classification")
                if isinstance(classification, Mapping):
                    self._failure_category = classification.get("category")
            return _copy_json(snapshot)

    def note_stall_attempt(
        self,
        *,
        stall_diagnostics: Mapping[str, Any] | None,
        failed_endpoint: str | None,
        failure_category: str | None,
        failed_phase: str | None = None,
        last_progress: Mapping[str, Any] | None = None,
        excluded_endpoint: str | None = None,
    ) -> None:
        with self._lock:
            if isinstance(stall_diagnostics, Mapping):
                self._stall_diagnostics = _copy_json(dict(stall_diagnostics))
            self._failed_endpoint = failed_endpoint
            self._failure_category = failure_category
            self._failed_phase = failed_phase
            self._last_progress_summary = (
                _copy_json(dict(last_progress)) if isinstance(last_progress, Mapping) else None
            )
            if excluded_endpoint and excluded_endpoint not in self._excluded_endpoints:
                self._excluded_endpoints.append(excluded_endpoint)

    def record_retry_result(
        self,
        retry_result: Mapping[str, Any] | None,
        *,
        excluded_endpoint: str | None = None,
    ) -> None:
        with self._lock:
            self._retry_result = (
                _copy_json(dict(retry_result)) if isinstance(retry_result, Mapping) else None
            )
            if excluded_endpoint and excluded_endpoint not in self._excluded_endpoints:
                self._excluded_endpoints.append(excluded_endpoint)

    def set_final_placement(self, placement: Mapping[str, Any] | None) -> None:
        with self._lock:
            self._final_placement = (
                _copy_json(dict(placement)) if isinstance(placement, Mapping) else None
            )

    def set_excluded_endpoints(self, endpoints: Iterable[str] | None) -> None:
        with self._lock:
            values: list[str] = []
            for endpoint in endpoints or ():
                text = str(endpoint or "").strip()
                if text and text not in values:
                    values.append(text)
            self._excluded_endpoints = values

    # -- evidence / diagnostics -------------------------------------------

    def _snapshot_locked(self, at: float) -> dict[str, Any]:
        base = self._tracker.snapshot()
        metrics = self._tracker.metrics
        stage = self._stage
        normalized_stage = _load_lifecycle.normalize_stage(stage) if stage else None
        terminal = normalized_stage in _load_lifecycle.TERMINAL_STAGES
        last_progress_at = base.get("last_progress_at")
        last_log_at = self._last_log_line_at
        if last_log_at is None or (
            isinstance(base.get("last_log_at"), (int, float))
            and float(base.get("last_log_at")) > float(last_log_at)
        ):
            last_log_at = base.get("last_log_at")
        last_progress_age_s = (
            round(max(0.0, at - float(last_progress_at)), 3)
            if isinstance(last_progress_at, (int, float))
            else None
        )
        activity_values = [
            float(value)
            for value in self._activity.values()
            if isinstance(value, (int, float)) and math.isfinite(float(value))
        ]
        if isinstance(last_progress_at, (int, float)):
            activity_values.append(float(last_progress_at))
        if isinstance(last_log_at, (int, float)):
            activity_values.append(float(last_log_at))
        last_activity_at = max(activity_values) if activity_values else None
        last_activity_age_s = (
            round(max(0.0, at - last_activity_at), 3)
            if last_activity_at is not None
            else None
        )

        # Progress: use observed bytes/buffers when present.  During llama.cpp
        # RPC buffer allocation there is no per-buffer callback, but the
        # coordinator process sampler still exposes cumulative file I/O.  Use
        # that as an explicitly labelled estimate instead of presenting the
        # fixed stage percentage (55.6% for rpc_buffers) as if it were transfer
        # progress.
        coordinator = self._coordinator_snapshot_locked(at, base)
        bytes_completed = metrics.get("bytes_completed")
        bytes_total = metrics.get("bytes_total")
        buffers_completed = metrics.get("buffers_completed")
        buffers_total = metrics.get("buffers_total")
        progress_pct: float | None = None
        progress_source = "unavailable"
        if (
            isinstance(bytes_completed, int)
            and isinstance(bytes_total, int)
            and bytes_total > 0
        ):
            progress_pct = round(
                max(0.0, min(100.0, (bytes_completed / bytes_total) * 100.0)), 1
            )
            progress_source = "observed_bytes"
        elif (
            isinstance(buffers_completed, int)
            and isinstance(buffers_total, int)
            and buffers_total > 0
        ):
            progress_pct = round(
                max(0.0, min(100.0, (buffers_completed / buffers_total) * 100.0)), 1
            )
            progress_source = "observed_buffers"
        elif (
            isinstance(coordinator.get("read_bytes"), int)
            and coordinator.get("read_bytes", 0) >= 0
        ):
            model_path = base.get("model_path") or self._model_path
            try:
                model_size = Path(str(model_path)).stat().st_size if model_path else 0
            except (OSError, TypeError, ValueError):
                model_size = 0
            if model_size > 0:
                bytes_completed = int(coordinator["read_bytes"])
                bytes_total = int(model_size)
                progress_pct = round(
                    max(0.0, min(100.0, (bytes_completed / bytes_total) * 100.0)), 1
                )
                progress_source = "process_io_estimate"
        elif normalized_stage:
            fraction = _load_lifecycle.stage_progress(normalized_stage)
            if fraction is not None:
                progress_pct = round(float(fraction) * 100.0, 1)
                progress_source = "stage_estimate"
        progress_ratio = (
            round(progress_pct / 100.0, 4) if progress_pct is not None else None
        )

        endpoint_rows = self._endpoint_rows_locked(at, last_progress_at)
        # Build disk evidence from the latest observed process state.
        disk_evidence: dict[str, Any] | None = None
        if self._disk_io_observation is not None:
            disk_evidence = load_stall.collect_disk_io_evidence(
                {"disk_io": self._disk_io_observation}
            )
        if disk_evidence is None:
            disk_evidence = load_stall.collect_disk_io_evidence(
                {"coordinator": coordinator}
            )
        partial_evidence = {
            "endpoints": endpoint_rows,
            "coordinator": coordinator,
            "recent_logs": list(self._recent_logs[-50:]),
            "error": base.get("error"),
            "error_kind": base.get("error_kind"),
            "last_log_event": self._last_log_event,
        }
        memory_summary = load_stall.collect_memory_pressure_signals(
            partial_evidence,
            configured_endpoints=list(self._endpoints)
            or [str(row.get("endpoint")) for row in endpoint_rows],
        )
        if not self._classification_finalized:
            evidence = self._classification_evidence_locked(at)
            self._classification = load_stall.classify_load_stall(
                evidence,
                now=at,
                inactivity_timeout_s=self._config["inactivity_timeout_s"],
            )
        classification = (
            _copy_json(self._classification)
            if isinstance(self._classification, Mapping)
            else load_stall.default_classification(at)
        )

        phase = base.get("phase") or stage
        recent_logs = list(self._recent_logs[-self._max_recent_logs :])
        last_progress_summary = None
        if last_progress_at is not None:
            last_progress_summary = {
                "at": last_progress_at,
                "age_s": last_progress_age_s,
                "phase": base.get("last_progress_phase") or phase,
                "source": progress_source
                if progress_source != "stage_estimate"
                else "stage_estimate",
                "log_phase": base.get("phase"),
            }

        # Diagnostics quality / evidence source mapping.
        process_dict = (
            dict(self._process_sample)
            if isinstance(self._process_sample, Mapping)
            else base.get("process")
        )
        socket_info = dict(self._socket_sample_info or {})
        process_source = (
            process_dict.get("platform")
            if isinstance(process_dict, Mapping) and process_dict.get("platform")
            else ("process_probe" if process_dict else "unavailable")
        )
        worker_sources = {
            endpoint: {
                "telemetry_observed": bool(meta.get("telemetry_observed")),
                "sources": dict(meta.get("sources") or {}),
            }
            for endpoint, meta in self._endpoint_meta.items()
            if isinstance(meta, Mapping)
        }
        evidence_sources = {
            "logs": {
                "source": "loader_log" if recent_logs else "unavailable",
                "count": len(recent_logs),
                "observed": bool(recent_logs),
                "last_at": last_log_at,
            },
            "process": {
                "source": process_source,
                "available": bool(
                    isinstance(process_dict, Mapping) and process_dict.get("available")
                )
                if process_dict
                else False,
                "observed_at": (
                    process_dict.get("sampled_at")
                    if isinstance(process_dict, Mapping)
                    else None
                ),
                "error": (
                    process_dict.get("error") if isinstance(process_dict, Mapping) else "unavailable"
                ),
            },
            "tcp_sockets": {
                "source": socket_info.get("source") or "unavailable",
                "available": bool(socket_info.get("available")),
                "observed_at": socket_info.get("observed_at"),
                "error": socket_info.get("error"),
                "sources": socket_info.get("sources") or {},
            },
            "worker_telemetry": {
                "source": "state_telemetry" if any(
                    bool(meta.get("telemetry_observed"))
                    for meta in self._endpoint_meta.values()
                    if isinstance(meta, Mapping)
                ) else "unavailable",
                "endpoints": worker_sources,
            },
            "coordinator_state": {
                "source": self._coordinator_state.get("source")
                if isinstance(self._coordinator_state, Mapping)
                else "unavailable",
                "observed": bool(self._coordinator_state),
                "observed_at": coordinator.get("sampled_at"),
            },
            "bytes_progress": {
                "source": (
                    "observed"
                    if progress_source == "observed_bytes"
                    else ("process_io_estimate" if progress_source == "process_io_estimate" else "unavailable")
                ),
                "observed": progress_source == "observed_bytes",
                "estimated": progress_source == "process_io_estimate",
            },
            "buffers_progress": {
                "source": "observed" if isinstance(buffers_completed, int) and isinstance(buffers_total, int) else "unavailable",
                "observed": bool(isinstance(buffers_completed, int) and isinstance(buffers_total, int)),
            },
            "health": {
                "source": "http_health_probe" if base.get("health") not in (None, HEALTH_UNKNOWN) else "unavailable",
                "state": base.get("health"),
                "observed_at": base.get("last_health_at"),
            },
        }
        diagnostics_quality = {
            "schema_version": 1,
            "progress_source": progress_source,
            "logs": evidence_sources["logs"],
            "process": evidence_sources["process"],
            "tcp_sockets": evidence_sources["tcp_sockets"],
            "worker_telemetry": evidence_sources["worker_telemetry"],
            "coordinator_state": evidence_sources["coordinator_state"],
            "bytes_progress": evidence_sources["bytes_progress"],
            "buffers_progress": evidence_sources["buffers_progress"],
            "health": evidence_sources["health"],
            "unavailable": [
                key
                for key, label in (
                    ("bytes_completed", isinstance(bytes_completed, int)),
                    ("buffers_completed", isinstance(buffers_completed, int)),
                    ("tcp_sockets", bool(socket_info.get("available"))),
                    ("process", bool(isinstance(process_dict, Mapping) and process_dict.get("available"))),
                    ("worker_telemetry", bool(evidence_sources["worker_telemetry"]["source"] != "unavailable")),
                )
                if not label
            ],
        }

        started_at = self._attempt_started_at or self._load_started_at
        elapsed = (
            round(max(0.0, (self._finished_at if self._finished_at is not None else at) - float(started_at)), 3)
            if started_at is not None
            else None
        )
        result = {
            "schema_version": 1,
            "active": bool(self._active),
            "status": self._status,
            "deployment_id": base.get("deployment_id") or self._deployment_id,
            "request_id": base.get("request_id") or self._request_id,
            "model": base.get("model") or self._model,
            "model_path": base.get("model_path") or self._model_path,
            "attempt": base.get("attempt", self._attempt),
            "phase": phase,
            "stage": stage,
            "log_phase": base.get("phase"),
            "progress_pct": progress_pct,
            "progress": progress_ratio,
            "progress_percent": progress_pct,
            "progress_source": progress_source,
            "bytes_completed": bytes_completed,
            "bytes_total": bytes_total,
            "buffers_completed": buffers_completed,
            "buffers_total": buffers_total,
            "started_at": started_at,
            "finished_at": self._finished_at,
            "elapsed_s": elapsed,
            "last_progress_at": last_progress_at,
            "last_progress_age_s": last_progress_age_s,
            "last_progress_phase": base.get("last_progress_phase"),
            "last_progress": _copy_json(last_progress_summary or self._last_progress_summary),
            "last_log_at": last_log_at,
            "last_log_event": _copy_json(self._last_log_event),
            "recent_logs": recent_logs,
            "last_activity_at": last_activity_at,
            "last_activity_age_s": last_activity_age_s,
            "activity": {
                key: value
                for key, value in sorted(self._activity.items())
                if isinstance(value, (int, float))
            },
            "endpoints": endpoint_rows,
            "coordinator": coordinator,
            "memory_pressure": _copy_json(memory_summary),
            "disk_io": _copy_json(disk_evidence),
            "classification": classification,
            "diagnostics_quality": diagnostics_quality,
            "evidence_sources": evidence_sources,
            "config": {
                "inactivity_timeout_s": self._config["inactivity_timeout_s"],
                "stall_replan_retries": self._config["stall_replan_retries"],
                "stall_recovery_enabled": self._config["stall_recovery_enabled"],
            },
            "stall_diagnostics": _copy_json(self._stall_diagnostics),
            "failed_endpoint": self._failed_endpoint,
            "failure_category": self._failure_category,
            "final_failure_category": self._final_failure_category,
            "failed_phase": self._failed_phase,
            "retry_result": _copy_json(self._retry_result),
            "final_placement": _copy_json(self._final_placement),
            "excluded_endpoints": list(self._excluded_endpoints),
            "stage_history": _copy_json(self._stage_history[-32:]),
        }
        return _copy_json(result)

    def _coordinator_snapshot_locked(self, at: float, base: Mapping[str, Any]) -> dict[str, Any]:
        coord_state = dict(self._coordinator_state or {})
        process = (
            dict(self._process_sample)
            if isinstance(self._process_sample, Mapping)
            else (dict(base.get("process")) if isinstance(base.get("process"), Mapping) else None)
        )
        pid = coord_state.get("pid")
        if not (isinstance(pid, int) and not isinstance(pid, bool) and pid > 0):
            pid = (process or {}).get("pid") or base.get("pid") or self._tracker.metadata.get("pid")
            if not (isinstance(pid, int) and not isinstance(pid, bool) and pid > 0):
                pid = None
        alive = coord_state.get("alive") if isinstance(coord_state.get("alive"), bool) else None
        running = coord_state.get("running") if isinstance(coord_state.get("running"), bool) else None
        state = coord_state.get("state")
        if state is None:
            if alive is True:
                state = "running"
            elif alive is False:
                state = "exited" if coord_state.get("exit_code") is not None else "missing"
            else:
                state = "unknown"
        rss_bytes = process.get("rss_bytes") if isinstance(process, Mapping) else base.get("rss_bytes")
        hwm_bytes = process.get("hwm_bytes") if isinstance(process, Mapping) else base.get("hwm_bytes")
        read_bytes = process.get("read_bytes") if isinstance(process, Mapping) else base.get("read_bytes")
        write_bytes = process.get("write_bytes") if isinstance(process, Mapping) else base.get("write_bytes")
        health_state = base.get("health") or HEALTH_UNKNOWN
        health_status_code = base.get("health_status_code")
        health_observed_at = base.get("last_health_at")
        health = {
            "state": health_state,
            "status": health_status_code if health_status_code is not None else health_state,
            "status_code": health_status_code,
            "observed_at": health_observed_at,
            "detail": base.get("health_detail"),
            "polls": base.get("health_polls"),
        }
        return _copy_json(
            {
                "alive": alive,
                "running": running,
                "state": state,
                "pid": pid,
                "exit_code": coord_state.get("exit_code"),
                "ready": coord_state.get("ready"),
                "rss_mib": _bytes_to_mib(rss_bytes) if rss_bytes is not None else None,
                "hwm_mib": _bytes_to_mib(hwm_bytes) if hwm_bytes is not None else None,
                "rss_bytes": _int_or_none(rss_bytes),
                "hwm_bytes": _int_or_none(hwm_bytes),
                "read_bytes": _int_or_none(read_bytes),
                "write_bytes": _int_or_none(write_bytes),
                "io_available": bool(process.get("io_available")) if isinstance(process, Mapping) else False,
                "memory_available": bool(process.get("memory_available")) if isinstance(process, Mapping) else False,
                "process_state": process.get("process_state") if isinstance(process, Mapping) else None,
                "disk_io_stalled": process.get("disk_io_stalled") if isinstance(process, Mapping) else None,
                "cpu_time_s": process.get("cpu_time_s") if isinstance(process, Mapping) else None,
                "cpu_percent": process.get("cpu_percent") if isinstance(process, Mapping) else None,
                "sampled_at": process.get("sampled_at") if isinstance(process, Mapping) else None,
                "process_observed_at": self._coordinator_sampled_at,
                "process_error": process.get("error") if isinstance(process, Mapping) else None,
                "process_io_error": process.get("io_error") if isinstance(process, Mapping) else None,
                "evidence_source": (
                    process.get("platform")
                    if isinstance(process, Mapping) and process.get("platform")
                    else ("process_probe" if process else "unavailable")
                ),
                "health_state": health_state,
                "health_status": health["status"],
                "health_status_code": health_status_code,
                "health_observed_at": health_observed_at,
                "health_detail": base.get("health_detail"),
                "health": health,
                "memory_pressure": _copy_json(
                    coord_state.get("memory_pressure")
                    if isinstance(coord_state.get("memory_pressure"), Mapping)
                    else (
                        process.get("memory_pressure")
                        if isinstance(process, Mapping)
                        and isinstance(process.get("memory_pressure"), Mapping)
                        else None
                    )
                ),
                "error": coord_state.get("error"),
                "provider_error": coord_state.get("provider_error"),
                "source": coord_state.get("source"),
            }
        )

    def _endpoint_rows_locked(
        self,
        at: float,
        last_progress_at: Any,
    ) -> list[dict[str, Any]]:
        endpoints = list(self._endpoints)
        if not endpoints and self._endpoint_socket_rows:
            endpoints = list(self._endpoint_socket_rows.keys())
        rows: list[dict[str, Any]] = []
        for endpoint in endpoints:
            socket_row = dict(self._endpoint_socket_rows.get(endpoint) or {})
            meta = dict(self._endpoint_meta.get(endpoint) or {})
            activity_at = self._endpoint_activity.get(endpoint)
            endpoint_last_activity = activity_at
            if isinstance(last_progress_at, (int, float)):
                endpoint_last_activity = max(
                    float(last_progress_at),
                    float(endpoint_last_activity or 0.0),
                )
            row = {
                "endpoint": endpoint,
                "connection_state": socket_row.get("connection_state") or "unavailable",
                "send_queue_bytes": socket_row.get("send_queue_bytes"),
                "recv_queue_bytes": socket_row.get("recv_queue_bytes"),
                "send_queue_stuck": socket_row.get("send_queue_stuck"),
                "send_queue_trend": socket_row.get("send_queue_trend"),
                "send_queue_stuck_reason": socket_row.get("send_queue_stuck_reason"),
                "send_queue_samples": socket_row.get("send_queue_samples"),
                "send_queue_observed_for_s": socket_row.get("send_queue_observed_for_s"),
                "send_queue_observed_since": socket_row.get("send_queue_observed_since"),
                "send_queue_delta_bytes": socket_row.get("send_queue_delta_bytes"),
                "send_queue_history": socket_row.get("send_queue_history") or [],
                "send_queue_observation_count": socket_row.get("send_queue_observation_count", 0),
                "socket_observed": bool(socket_row.get("socket_observed")),
                "socket_observation_available": (
                    socket_row.get("socket_observation_available")
                    if isinstance(socket_row.get("socket_observation_available"), bool)
                    else bool(self._socket_sample_info.get("available"))
                ),
                "socket_observed_at": socket_row.get("socket_observed_at"),
                "socket_error": socket_row.get("socket_error"),
                "local_address": socket_row.get("local_address"),
                "local_port": socket_row.get("local_port"),
                "remote_address": socket_row.get("remote_address"),
                "remote_port": socket_row.get("remote_port"),
                "state_code": socket_row.get("state_code"),
                "inode": socket_row.get("inode"),
                "last_queue_activity_at": socket_row.get("last_queue_activity_at"),
                "worker_rss_mib": meta.get("worker_rss_mib"),
                "worker_rss_source": meta.get("worker_rss_source"),
                "memory_pressure": _copy_json(meta.get("memory_pressure")),
                "reachable": meta.get("reachable") if isinstance(meta.get("reachable"), bool) else None,
                "probe_state": meta.get("probe_state"),
                "telemetry_observed": bool(meta.get("telemetry_observed")),
                "telemetry_observed_at": meta.get("observed_at"),
                "last_progress_at": last_progress_at if isinstance(last_progress_at, (int, float)) else None,
                "last_activity_at": endpoint_last_activity,
                "last_observed_at": socket_row.get("socket_observed_at"),
                "evidence_sources": {
                    "socket": (
                        self._socket_sample_info.get("source")
                        if socket_row.get("socket_observation_available")
                        else "unavailable"
                    ),
                    "worker_telemetry": (
                        meta.get("sources")
                        if isinstance(meta.get("sources"), Mapping)
                        else None
                    ),
                },
            }
            rows.append(_copy_json(row))
        return rows

    def _classification_evidence_locked(
        self,
        at: float,
        *,
        overrides: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        base = self._tracker.snapshot()
        stage = self._stage
        phase = base.get("phase") or stage
        last_progress_at = base.get("last_progress_at")
        metrics = self._tracker.metrics
        endpoint_rows = self._endpoint_rows_locked(at, last_progress_at)
        coordinator = self._coordinator_snapshot_locked(at, base)
        evidence: dict[str, Any] = {
            "now": at,
            "started_at": self._attempt_started_at or self._load_started_at,
            "phase": phase,
            "stage": stage,
            "log_phase": base.get("phase"),
            "last_progress_at": last_progress_at,
            "last_log_at": self._last_log_line_at or base.get("last_log_at"),
            "last_log_event": _copy_json(self._last_log_event),
            "recent_logs": list(self._recent_logs[-50:]),
            "last_activity_at": max(
                [
                    float(value)
                    for value in self._activity.values()
                    if isinstance(value, (int, float))
                ]
                or [0.0]
            )
            if self._activity
            else None,
            "activity": {
                key: value
                for key, value in self._activity.items()
                if isinstance(value, (int, float))
            },
            "endpoints": endpoint_rows,
            "coordinator": coordinator,
            "error": base.get("error"),
            "error_kind": base.get("error_kind"),
            "progress_pct": self._snapshot_progress_pct_locked(stage, metrics, coordinator),
            "progress_source": self._snapshot_progress_source_locked(stage, metrics, coordinator),
            "bytes_completed": (
                metrics.get("bytes_completed")
                if isinstance(metrics.get("bytes_completed"), int)
                else self._process_io_bytes_locked(coordinator)[0]
            ),
            "bytes_total": (
                metrics.get("bytes_total")
                if isinstance(metrics.get("bytes_total"), int)
                else self._process_io_bytes_locked(coordinator)[1]
            ),
            "buffers_completed": metrics.get("buffers_completed"),
            "buffers_total": metrics.get("buffers_total"),
            "inactivity_timeout_s": self._config["inactivity_timeout_s"],
            "configured_endpoints": list(self._endpoints),
            "dashboard": _copy_json(self._dashboard_state)
            if isinstance(self._dashboard_state, Mapping)
            else None,
        }
        for key in (
            "transfer_progress_at",
            "bytes_progress_at",
            "buffers_progress_at",
            "socket_activity_at",
            "io_activity_at",
            "cpu_activity_at",
        ):
            if key in self._activity:
                evidence[key] = self._activity[key]
        if self._disk_io_observation is not None:
            evidence["disk_io"] = _copy_json(self._disk_io_observation)
        if overrides:
            evidence.update(dict(overrides))
        return evidence

    def _process_io_bytes_locked(
        self, coordinator: Mapping[str, Any] | None
    ) -> tuple[int | None, int | None]:
        if not isinstance(coordinator, Mapping):
            return None, None
        read_bytes = coordinator.get("read_bytes")
        if not isinstance(read_bytes, int) or read_bytes < 0:
            return None, None
        base = self._tracker.snapshot()
        model_path = base.get("model_path") or self._model_path
        try:
            model_size = Path(str(model_path)).stat().st_size if model_path else 0
        except (OSError, TypeError, ValueError):
            model_size = 0
        if model_size <= 0:
            return None, None
        return int(read_bytes), int(model_size)

    def _snapshot_progress_pct_locked(
        self,
        stage: str | None,
        metrics: Mapping[str, Any],
        coordinator: Mapping[str, Any] | None = None,
    ) -> float | None:
        bytes_completed = metrics.get("bytes_completed")
        bytes_total = metrics.get("bytes_total")
        if isinstance(bytes_completed, int) and isinstance(bytes_total, int) and bytes_total > 0:
            return round(max(0.0, min(100.0, (bytes_completed / bytes_total) * 100.0)), 1)
        buffers_completed = metrics.get("buffers_completed")
        buffers_total = metrics.get("buffers_total")
        if isinstance(buffers_completed, int) and isinstance(buffers_total, int) and buffers_total > 0:
            return round(max(0.0, min(100.0, (buffers_completed / buffers_total) * 100.0)), 1)
        io_completed, io_total = self._process_io_bytes_locked(coordinator)
        if io_completed is not None and io_total:
            return round(max(0.0, min(100.0, (io_completed / io_total) * 100.0)), 1)
        normalized = _load_lifecycle.normalize_stage(stage) if stage else None
        if normalized:
            fraction = _load_lifecycle.stage_progress(normalized)
            if fraction is not None:
                return round(float(fraction) * 100.0, 1)
        return None

    def _snapshot_progress_source_locked(
        self,
        stage: str | None,
        metrics: Mapping[str, Any],
        coordinator: Mapping[str, Any] | None = None,
    ) -> str:
        if isinstance(metrics.get("bytes_completed"), int) and isinstance(metrics.get("bytes_total"), int):
            return "observed_bytes"
        if isinstance(metrics.get("buffers_completed"), int) and isinstance(metrics.get("buffers_total"), int):
            return "observed_buffers"
        io_completed, io_total = self._process_io_bytes_locked(coordinator)
        if io_completed is not None and io_total:
            return "process_io_estimate"
        normalized = _load_lifecycle.normalize_stage(stage) if stage else None
        if normalized and _load_lifecycle.stage_progress(normalized) is not None:
            return "stage_estimate"
        return "unavailable"

    def _evaluate_classification_locked(
        self,
        at: float,
        *,
        store: bool = True,
        overrides: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        evidence = self._classification_evidence_locked(at, overrides=overrides)
        classification = load_stall.classify_load_stall(
            evidence,
            now=at,
            inactivity_timeout_s=self._config["inactivity_timeout_s"],
        )
        if store:
            self._classification = _copy_json(classification)
            self._last_eval_at = at
        return _copy_json(classification)

    def classification(self, now: float | None = None) -> dict[str, Any] | None:
        at = self._now(now)
        with self._lock:
            if self._classification_finalized and isinstance(self._classification, Mapping):
                return _copy_json(self._classification)
            return self._evaluate_classification_locked(at, store=True)

    def diagnostic_snapshot(self, now: float | None = None) -> dict[str, Any]:
        at = self._now(now)
        with self._lock:
            return self._snapshot_locked(at)

    snapshot = diagnostic_snapshot
    to_dict = diagnostic_snapshot

    # -- finalization ------------------------------------------------------

    def finish_success(
        self,
        *,
        now: float | None = None,
        final_placement: Mapping[str, Any] | None = None,
        retry_result: Mapping[str, Any] | None = None,
        excluded_endpoints: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        at = self._now(now)
        with self._lock:
            if final_placement is not None:
                self._final_placement = _copy_json(dict(final_placement))
            if retry_result is not None:
                self._retry_result = _copy_json(dict(retry_result))
            if excluded_endpoints is not None:
                self.set_excluded_endpoints(excluded_endpoints)
            self._stage = _load_lifecycle.STAGE_READY
            self._stage_started_at = at
            self._activity["stage"] = at
            self._tracker.note_progress(phase=self._stage, now=at)
            self._active = False
            self._status = "succeeded"
            self._finished_at = at
            self._classification = _copy_json(
                {
                    "category": load_stall.CATEGORY_SUCCEEDED,
                    "label": load_stall.CATEGORY_LABELS.get(
                        load_stall.CATEGORY_SUCCEEDED, "Load completed"
                    ),
                    "reason": "Load completed successfully",
                    "stalled_endpoint": None,
                    "evidence": {
                        "stage": self._stage,
                        "status": "succeeded",
                        "log_phase": self._tracker.phase,
                    },
                    "at": at,
                }
            )
            self._classification_finalized = True
            self._final_failure_category = None
            return self._snapshot_locked(at)

    def finish_failure(
        self,
        *,
        now: float | None = None,
        existing_category: str | None = None,
        failure_reason: str | None = None,
        classification: Mapping[str, Any] | None = None,
        final_placement: Mapping[str, Any] | None = None,
        retry_result: Mapping[str, Any] | None = None,
        failed_endpoint: str | None = None,
        failed_phase: str | None = None,
        last_progress: Mapping[str, Any] | None = None,
        stall_diagnostics: Mapping[str, Any] | None = None,
        excluded_endpoints: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        at = self._now(now)
        with self._lock:
            self._active = False
            self._status = "failed"
            self._finished_at = at
            if self._stage not in {
                _load_lifecycle.STAGE_FAILED,
                _load_lifecycle.STAGE_CANCELLED,
            }:
                self._stage = _load_lifecycle.STAGE_FAILED
            if isinstance(classification, Mapping):
                self._classification = _copy_json(dict(classification))
            else:
                overrides: dict[str, Any] = {"final_failure": True}
                if existing_category:
                    overrides["existing_category"] = existing_category
                if failure_reason:
                    overrides["failure_reason"] = failure_reason
                self._classification = self._evaluate_classification_locked(
                    at, store=True, overrides=overrides
                )
            self._classification_finalized = True
            if isinstance(stall_diagnostics, Mapping):
                self._stall_diagnostics = _copy_json(dict(stall_diagnostics))
            if failed_endpoint is not None:
                self._failed_endpoint = failed_endpoint
            if failed_phase is not None:
                self._failed_phase = failed_phase
            if isinstance(last_progress, Mapping):
                self._last_progress_summary = _copy_json(dict(last_progress))
            if isinstance(retry_result, Mapping):
                self._retry_result = _copy_json(dict(retry_result))
            if isinstance(final_placement, Mapping):
                self._final_placement = _copy_json(dict(final_placement))
            if excluded_endpoints is not None:
                self.set_excluded_endpoints(excluded_endpoints)
            if not self._failure_category:
                self._failure_category = (
                    self._classification.get("category")
                    if isinstance(self._classification, Mapping)
                    else None
                )
            self._final_failure_category = (
                self._classification.get("category")
                if isinstance(self._classification, Mapping)
                else None
            )
            return self._snapshot_locked(at)

    def finish_cancelled(
        self,
        *,
        now: float | None = None,
        reason: str | None = None,
    ) -> dict[str, Any]:
        at = self._now(now)
        with self._lock:
            self._active = False
            self._status = "cancelled"
            self._stage = _load_lifecycle.STAGE_CANCELLED
            self._finished_at = at
            self._classification = self._evaluate_classification_locked(
                at,
                store=True,
                overrides={
                    "operator_cancelled": True,
                    "cancel_reason": reason or "Load cancelled by operator.",
                },
            )
            self._classification_finalized = True
            self._failure_category = "cancelled"
            self._final_failure_category = "cancelled"
            return self._snapshot_locked(at)

    @property
    def active(self) -> bool:
        with self._lock:
            return bool(self._active)

    @property
    def stop_reason(self) -> str | None:
        with self._lock:
            return self._stop_reason

    @property
    def wait_clock(self) -> Callable[[], float]:
        return self._wait_clock

    @property
    def sleep(self) -> Callable[[float], None]:
        return self._sleep

    @property
    def poll_interval_s(self) -> float:
        with self._lock:
            return float(self._poll_interval_s)

    @property
    def config_values(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._config)


def empty_load_progress_snapshot(now: float | None = None) -> dict[str, Any]:
    """JSON-safe idle diagnostics payload when no load has been observed."""
    at = float(now if now is not None else time.time())
    config = load_stall.load_stall_config()
    return {
        "schema_version": 1,
        "active": False,
        "status": "idle",
        "deployment_id": None,
        "request_id": None,
        "model": None,
        "model_path": None,
        "attempt": None,
        "phase": None,
        "stage": None,
        "log_phase": None,
        "progress_pct": None,
        "progress": None,
        "progress_percent": None,
        "progress_source": "unavailable",
        "bytes_completed": None,
        "bytes_total": None,
        "buffers_completed": None,
        "buffers_total": None,
        "started_at": None,
        "finished_at": None,
        "elapsed_s": None,
        "last_progress_at": None,
        "last_progress_age_s": None,
        "last_progress_phase": None,
        "last_progress": None,
        "last_log_at": None,
        "last_log_event": None,
        "recent_logs": [],
        "last_activity_at": None,
        "last_activity_age_s": None,
        "activity": {},
        "endpoints": [],
        "coordinator": {
            "alive": None,
            "running": None,
            "state": "unknown",
            "pid": None,
            "exit_code": None,
            "rss_mib": None,
            "hwm_mib": None,
            "rss_bytes": None,
            "hwm_bytes": None,
            "read_bytes": None,
            "write_bytes": None,
            "io_available": False,
            "memory_available": False,
            "process_state": None,
            "disk_io_stalled": None,
            "sampled_at": None,
            "evidence_source": "unavailable",
            "health_state": HEALTH_UNKNOWN,
            "health_status": HEALTH_UNKNOWN,
            "health_status_code": None,
            "health_observed_at": None,
            "health_detail": None,
            "health": {
                "state": HEALTH_UNKNOWN,
                "status": HEALTH_UNKNOWN,
                "status_code": None,
                "observed_at": None,
                "detail": None,
                "polls": 0,
            },
        },
        "memory_pressure": None,
        "disk_io": None,
        "classification": load_stall.default_classification(at),
        "diagnostics_quality": {
            "schema_version": 1,
            "progress_source": "unavailable",
            "unavailable": [
                "bytes_completed",
                "buffers_completed",
                "tcp_sockets",
                "process",
                "worker_telemetry",
                "logs",
            ],
        },
        "evidence_sources": {
            "logs": {"source": "unavailable", "count": 0, "observed": False, "last_at": None},
            "process": {"source": "unavailable", "available": False, "observed_at": None, "error": "unavailable"},
            "tcp_sockets": {"source": "unavailable", "available": False, "observed_at": None, "error": "unavailable", "sources": {}},
            "worker_telemetry": {"source": "unavailable", "endpoints": {}},
            "coordinator_state": {"source": "unavailable", "observed": False, "observed_at": None},
            "bytes_progress": {"source": "unavailable", "observed": False},
            "buffers_progress": {"source": "unavailable", "observed": False},
            "health": {"source": "unavailable", "state": HEALTH_UNKNOWN, "observed_at": None},
        },
        "config": {
            "inactivity_timeout_s": config["load_inactivity_timeout_s"],
            "stall_replan_retries": config["stall_replan_retries"],
            "stall_recovery_enabled": config["stall_recovery_enabled"],
        },
        "stall_diagnostics": None,
        "failed_endpoint": None,
        "failure_category": None,
        "final_failure_category": None,
        "failed_phase": None,
        "retry_result": None,
        "final_placement": None,
        "excluded_endpoints": [],
        "stage_history": [],
    }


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
    "LoadProgressMonitor",
    "LoadProgressTracker",
    "classify_log_line",
    "empty_load_progress_snapshot",
    "extract_worker_telemetry",
    "parse_line",
    "parse_log_line",
    "parse_log_lines",
]
