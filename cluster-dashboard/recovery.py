#!/usr/bin/env python3
"""Stage C recovery state machine (INFERENCE_PLAN §4) — mocks first.

On worker loss the machine:

  worker failure
    → mark generation interrupted (if mid-generation)
    → capture diagnostics
    → quarantine failed worker
    → check remaining capacity against validated core
    → recalculate placement
    → restart coordinator (bounded: ≤1 clean reload of validated core)
    → validate health + placement + canary completion
    → resume service **or** actionable stop

Hard rules (never violated by this module):
  * No unlimited restart loops (``MAX_CORE_RELOADS == 1``).
  * No silent Ollama / backend engine switch.
  * No automatic replay of the user request.
  * Conversation history handoff fields are always present in the API result.
  * Quarantined peers stay out until **explicit** requalification.

Optional imports
----------------
``core_profile`` and ``worker_states`` are used when present. If missing,
duck-typed Protocols / local fallbacks apply so unit tests stay isolated.

Integration points for later ``distributed.load_model`` wiring
--------------------------------------------------------------
Call sites (do **not** edit ``distributed.py`` from this module):

1. **Load-time peer loss** inside ``load_model`` / readiness poll::

       from recovery import handle_worker_loss, LOSS_LOAD_TIME
       result = handle_worker_loss(
           failed_endpoint=ep,
           loss_phase=LOSS_LOAD_TIME,
           model_path=path,
           ctx=ctx,
           active_endpoints=list(frozen_endpoints),
           devices=devices,
           deps=RecoveryDeps(...),  # bound to unload / estimate_placement / load
       )

2. **Mid-generation RPC / worker failure** in chat streaming::

       result = handle_worker_loss(
           ...,
           loss_phase=LOSS_MID_GENERATION,
           generation_active=True,
           partial_assistant_text=buf,
           conversation_messages=history,
           session_id=sid,
       )
       # Return result["conversation_handoff"] to the client; do not auto-retry.

3. **Deps binding** (suggested)::

       RecoveryDeps(
           capture_diagnostics=server_diagnostics.begin_session / snapshot,
           quarantine_worker=worker_states.quarantine (or local registry),
           check_capacity=lambda ...: estimate_placement(...).get("ok"),
           recalculate_placement=estimate_placement filtered to core,
           reload_coordinator=unload + load_model(core only, max_retries=0),
           run_canary=short completion against /completion,
           health_check=server_healthy,
           verify_placement=placement_match,
       )

4. After ``outcome == "resumed"`` and ``accepting_requests``, clear deployment
   DEGRADED via existing ``_reset_deployment_healthy``. On ``stopped``, surface
   ``reason`` / ``actions`` to the dashboard; leave circuit open.

5. Rejoin path: only ``requalify_peer(endpoint, ...)`` (operator / Stage D
   harness) may clear quarantine — never automatic on rediscovery.
"""

from __future__ import annotations

import threading
import time
from queue import Queue
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Protocol, runtime_checkable

# ---------------------------------------------------------------------------
# Optional peers (other agents may land these; never hard-fail if absent)
# ---------------------------------------------------------------------------

try:
    from core_profile import (  # type: ignore
        CORE_PROFILE_NAME,
        LaunchProfile,
        get_core_profile,
        is_core_endpoint,
        normalize_endpoint,
    )
except ImportError:  # pragma: no cover - exercised when core_profile absent
    CORE_PROFILE_NAME = "core"

    @dataclass(frozen=True)
    class LaunchProfile:  # type: ignore[no-redef]
        name: str
        endpoints: tuple[str, ...]
        members: tuple[str, ...] = ()

        def as_dict(self) -> dict[str, Any]:
            return {
                "name": self.name,
                "endpoints": list(self.endpoints),
                "members": list(self.members),
            }

    def normalize_endpoint(endpoint: str) -> str:
        raw = (endpoint or "").strip()
        if not raw:
            return ""
        host, sep, port = raw.rpartition(":")
        if not sep or not port.isdigit():
            return raw.lower()
        host = host.strip().strip("[]").lower()
        if host == "localhost":
            host = "127.0.0.1"
        return f"{host}:{int(port)}"

    def get_core_profile(**_kwargs: Any) -> LaunchProfile:
        return LaunchProfile(
            name=CORE_PROFILE_NAME,
            endpoints=("127.0.0.1:50052", "cluster-server:50052"),
            members=("pc", "cluster-server"),
        )

    def is_core_endpoint(endpoint: str, core: Any = None) -> bool:
        allowed = list(core.endpoints) if hasattr(core, "endpoints") else list(core or ())
        if not allowed:
            allowed = list(get_core_profile().endpoints)
        target = normalize_endpoint(endpoint)
        return bool(target) and target in {normalize_endpoint(e) for e in allowed}


import worker_states


# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------

MAX_CORE_RELOADS = 1
DEFAULT_STEP_TIMEOUT_SECONDS = 30.0
MAX_STEP_TIMEOUT_SECONDS = 300.0
DEFAULT_RELOAD_TIMEOUT_SECONDS = 620.0
MAX_RELOAD_TIMEOUT_SECONDS = 900.0
DEFAULT_CANARY_TIMEOUT_SECONDS = 70.0
ENGINE_ID = "llama.cpp-rpc"

LOSS_LOAD_TIME = "load_time"
LOSS_MID_GENERATION = "mid_generation"
VALID_LOSS_PHASES = frozenset({LOSS_LOAD_TIME, LOSS_MID_GENERATION})

OUTCOME_RESUMED = "resumed"
OUTCOME_STOPPED = "stopped"

STATE_IDLE = "idle"
STATE_WORKER_FAILED = "worker_failed"
STATE_GENERATION_INTERRUPTED = "generation_interrupted"
STATE_DIAGNOSTICS_CAPTURED = "diagnostics_captured"
STATE_WORKER_QUARANTINED = "worker_quarantined"
STATE_CHECKING_CAPACITY = "checking_capacity"
STATE_PLACEMENT_RECALCULATED = "placement_recalculated"
STATE_COORDINATOR_RELOADING = "coordinator_reloading"
STATE_CANARY_VALIDATING = "canary_validating"
STATE_SERVICE_RESUMED = "service_resumed"
STATE_STOPPED = "stopped"

_lock = threading.Lock()
_machine_state: dict[str, Any] = {
    "state": STATE_IDLE,
    "last_result": None,
    "reload_count_session": 0,
}


# ---------------------------------------------------------------------------
# Protocols / deps (mockable)
# ---------------------------------------------------------------------------


@runtime_checkable
class CapacityResultLike(Protocol):
    def get(self, key: str, default: Any = None) -> Any: ...


class RecoveryDeps:
    """Injectable side effects. All callables are optional; missing ones fail closed."""

    def __init__(
        self,
        *,
        capture_diagnostics: Callable[..., dict[str, Any]] | None = None,
        quarantine_worker: Callable[..., None] | None = None,
        check_capacity: Callable[..., dict[str, Any]] | None = None,
        recalculate_placement: Callable[..., dict[str, Any]] | None = None,
        reload_coordinator: Callable[..., dict[str, Any]] | None = None,
        run_canary: Callable[..., dict[str, Any]] | None = None,
        health_check: Callable[..., bool] | None = None,
        verify_placement: Callable[..., bool] | None = None,
        clock: Callable[[], float] | None = None,
        step_timeout_seconds: float = DEFAULT_STEP_TIMEOUT_SECONDS,
        reload_timeout_seconds: float = DEFAULT_RELOAD_TIMEOUT_SECONDS,
        canary_timeout_seconds: float = DEFAULT_CANARY_TIMEOUT_SECONDS,
    ) -> None:
        timeout = float(step_timeout_seconds)
        if not 0 < timeout <= MAX_STEP_TIMEOUT_SECONDS:
            raise ValueError(
                f"step_timeout_seconds must be > 0 and <= {MAX_STEP_TIMEOUT_SECONDS}"
            )
        reload_timeout = float(reload_timeout_seconds)
        if not 0 < reload_timeout <= MAX_RELOAD_TIMEOUT_SECONDS:
            raise ValueError(
                "reload_timeout_seconds must be > 0 and "
                f"<= {MAX_RELOAD_TIMEOUT_SECONDS}"
            )
        canary_timeout = float(canary_timeout_seconds)
        if not 0 < canary_timeout <= MAX_STEP_TIMEOUT_SECONDS:
            raise ValueError(
                "canary_timeout_seconds must be > 0 and "
                f"<= {MAX_STEP_TIMEOUT_SECONDS}"
            )
        self.capture_diagnostics = capture_diagnostics
        self.quarantine_worker = quarantine_worker
        self.check_capacity = check_capacity
        self.recalculate_placement = recalculate_placement
        self.reload_coordinator = reload_coordinator
        self.run_canary = run_canary
        self.health_check = health_check
        self.verify_placement = verify_placement
        self.clock = clock or time.monotonic
        self.step_timeout_seconds = timeout
        self.reload_timeout_seconds = reload_timeout
        self.canary_timeout_seconds = canary_timeout


def _call_bounded(
    callback: Callable[..., Any],
    *,
    timeout_seconds: float,
    step: str,
    args: tuple[Any, ...] = (),
    kwargs: dict[str, Any] | None = None,
) -> Any:
    """Run an injected hook without letting a hung hook block recovery forever.

    Python cannot safely cancel a running thread. Timed-out hooks therefore
    remain daemonized; side-effecting hooks must themselves be idempotent and
    must use bounded I/O. Recovery never treats a timed-out hook as success.
    """
    result: Queue[tuple[bool, Any]] = Queue(maxsize=1)

    def invoke() -> None:
        try:
            result.put((True, callback(*(args or ()), **(kwargs or {}))))
        except Exception as exc:  # noqa: BLE001 - delivered to the state machine
            result.put((False, exc))

    thread = threading.Thread(target=invoke, name=f"recovery-{step}", daemon=True)
    thread.start()
    thread.join(timeout_seconds)
    if thread.is_alive():
        raise TimeoutError(f"{step} timed out after {timeout_seconds:g}s")
    succeeded, value = result.get_nowait()
    if not succeeded:
        raise value
    return value


@dataclass
class ConversationHandoff:
    """Client-facing history handoff — never implies auto-replay."""

    preserve_history: bool = True
    session_id: str | None = None
    messages: list[dict[str, Any]] = field(default_factory=list)
    partial_assistant_text: str | None = None
    generation_interrupted: bool = False
    incomplete: bool = False
    auto_replay: bool = False
    user_request_replayed: bool = False
    engine: str = ENGINE_ID
    engine_switched: bool = False

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RecoveryResult:
    ok: bool
    outcome: str
    state: str
    reason: str | None
    loss_phase: str
    failed_endpoint: str
    failed_name: str | None
    quarantined_endpoints: list[str]
    reload_count: int
    canary_passed: bool | None
    accepting_requests: bool
    placement: dict[str, Any] | None
    diagnostics: dict[str, Any] | None
    conversation_handoff: dict[str, Any]
    steps: list[dict[str, Any]]
    detection_ms: float
    restoration_ms: float | None
    engine_switched: bool = False
    user_request_replayed: bool = False
    core_profile: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Quarantine (local + optional worker_states)
# ---------------------------------------------------------------------------


def reset_recovery_for_tests() -> None:
    with _lock:
        _machine_state["state"] = STATE_IDLE
        _machine_state["last_result"] = None
        _machine_state["reload_count_session"] = 0


def is_quarantined(endpoint: str) -> bool:
    key = normalize_endpoint(endpoint)
    return bool(key and worker_states.is_quarantined(key))


def quarantined_endpoints() -> list[str]:
    return sorted(
        str(row.get("endpoint") or "")
        for row in worker_states.snapshot()
        if row.get("state") == worker_states.QUARANTINED
    )


def _record_quarantine(endpoint: str, *, reason: str, name: str | None = None) -> None:
    key = normalize_endpoint(endpoint)
    if not key:
        return
    worker_states.quarantine(key, reason=reason, name=name)


def requalify_peer(
    endpoint: str,
    *,
    explicit: bool = False,
    operator: str | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """Clear quarantine only when ``explicit=True`` (operator / Stage D harness).

    Automatic rediscovery must not call this with ``explicit=False`` — that path
    is rejected so peers cannot silently rejoin the serving set.
    """
    key = normalize_endpoint(endpoint)
    if not key:
        return {"ok": False, "reason": "invalid endpoint"}
    if not explicit:
        return {
            "ok": False,
            "reason": "requalification requires explicit=True (no automatic rejoin)",
            "endpoint": key,
        }
    existed = worker_states.is_quarantined(key)
    if existed:
        worker_states.requalify(
            key,
            detail=notes or "explicit requalification",
        )
    return {
        "ok": True,
        "endpoint": key,
        "was_quarantined": existed,
        "operator": operator,
        "notes": notes,
        "explicit": True,
    }


def recovery_status() -> dict[str, Any]:
    with _lock:
        last = _machine_state["last_result"]
        payload = {
            "state": _machine_state["state"],
            "last_result": dict(last) if isinstance(last, dict) else last,
            "reload_count_session": int(_machine_state["reload_count_session"] or 0),
            "quarantined": quarantined_endpoints(),
            "max_core_reloads": MAX_CORE_RELOADS,
            "engine": ENGINE_ID,
        }
    return payload


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------


def _step(steps: list[dict[str, Any]], step: str, **extra: Any) -> None:
    row = {"step": step, "t": time.time()}
    row.update(extra)
    steps.append(row)


def _set_state(state: str) -> None:
    with _lock:
        _machine_state["state"] = state


def _build_handoff(
    *,
    generation_active: bool,
    loss_phase: str,
    session_id: str | None,
    messages: list[dict[str, Any]] | None,
    partial_assistant_text: str | None,
) -> ConversationHandoff:
    interrupted = bool(generation_active) or loss_phase == LOSS_MID_GENERATION
    return ConversationHandoff(
        preserve_history=True,
        session_id=session_id,
        messages=list(messages or []),
        partial_assistant_text=partial_assistant_text,
        generation_interrupted=interrupted,
        incomplete=interrupted,
        auto_replay=False,
        user_request_replayed=False,
        engine=ENGINE_ID,
        engine_switched=False,
    )


def _remaining_core_endpoints(
    core: LaunchProfile,
    failed_endpoint: str,
    active_endpoints: list[str] | None,
) -> list[str]:
    failed = normalize_endpoint(failed_endpoint)
    base = list(active_endpoints) if active_endpoints is not None else list(core.endpoints)
    out: list[str] = []
    seen: set[str] = set()
    for ep in base:
        key = normalize_endpoint(ep)
        if not key or key == failed or key in seen:
            continue
        if is_quarantined(key):
            continue
        # Prefer core membership; non-core actives are dropped on recovery reload.
        if not is_core_endpoint(key, core):
            continue
        seen.add(key)
        out.append(key)
    return out


def handle_worker_loss(
    *,
    failed_endpoint: str,
    loss_phase: str,
    deps: RecoveryDeps | None = None,
    failed_name: str | None = None,
    model_id: str | None = None,
    model_path: str | None = None,
    ctx: int = 2048,
    core_profile: LaunchProfile | None = None,
    active_endpoints: list[str] | None = None,
    devices: list[dict[str, Any]] | None = None,
    generation_active: bool = False,
    session_id: str | None = None,
    conversation_messages: list[dict[str, Any]] | None = None,
    partial_assistant_text: str | None = None,
    required_weight_mib: float | None = None,
) -> dict[str, Any]:
    """Run the recovery state machine for one worker-loss event.

    Returns a plain dict (``RecoveryResult.as_dict``) suitable for API / tests.
    """
    deps = deps or RecoveryDeps()
    clock = deps.clock
    t0 = clock()
    steps: list[dict[str, Any]] = []

    if loss_phase not in VALID_LOSS_PHASES:
        raise ValueError(f"loss_phase must be one of {sorted(VALID_LOSS_PHASES)}")

    failed_key = normalize_endpoint(failed_endpoint)
    if not failed_key:
        raise ValueError("failed_endpoint is required")

    core = core_profile or get_core_profile()
    handoff = _build_handoff(
        generation_active=generation_active,
        loss_phase=loss_phase,
        session_id=session_id,
        messages=conversation_messages,
        partial_assistant_text=partial_assistant_text,
    )

    _set_state(STATE_WORKER_FAILED)
    _step(steps, "worker_failed", endpoint=failed_key, name=failed_name, loss_phase=loss_phase)
    detection_ms = round((clock() - t0) * 1000.0, 3)

    # 1) Mark generation interrupted
    if handoff.generation_interrupted:
        _set_state(STATE_GENERATION_INTERRUPTED)
        _step(
            steps,
            "generation_interrupted",
            incomplete=True,
            partial_len=len(handoff.partial_assistant_text or ""),
        )

    # 2) Capture diagnostics
    diagnostics: dict[str, Any] | None = None
    if deps.capture_diagnostics is not None:
        try:
            diagnostics = dict(
                _call_bounded(
                    deps.capture_diagnostics,
                    timeout_seconds=deps.step_timeout_seconds,
                    step="capture_diagnostics",
                    kwargs={
                        "failed_endpoint": failed_key,
                        "loss_phase": loss_phase,
                        "model_path": model_path,
                        "model_id": model_id,
                    },
                )
            )
        except Exception as exc:  # noqa: BLE001 — diagnostics must not block quarantine
            diagnostics = {"ok": False, "error": str(exc)}
    else:
        diagnostics = {
            "ok": True,
            "mock": True,
            "failed_endpoint": failed_key,
            "loss_phase": loss_phase,
        }
    _set_state(STATE_DIAGNOSTICS_CAPTURED)
    _step(steps, "diagnostics_captured", diagnostics_ok=bool(diagnostics.get("ok", True)))

    # 3) Quarantine worker
    _record_quarantine(failed_key, reason=f"worker_loss:{loss_phase}", name=failed_name)
    if deps.quarantine_worker is not None:
        try:
            _call_bounded(
                deps.quarantine_worker,
                timeout_seconds=deps.step_timeout_seconds,
                step="quarantine_worker",
                args=(failed_key,),
                kwargs={
                    "reason": f"worker_loss:{loss_phase}",
                    "name": failed_name,
                },
            )
        except TypeError:
            try:
                _call_bounded(
                    deps.quarantine_worker,
                    timeout_seconds=deps.step_timeout_seconds,
                    step="quarantine_worker",
                    args=(failed_key,),
                )
            except Exception:  # noqa: BLE001 — shared state is already quarantined
                pass
        except Exception:  # noqa: BLE001 — shared state is already quarantined
            pass
    _set_state(STATE_WORKER_QUARANTINED)
    _step(steps, "worker_quarantined", endpoint=failed_key)

    reload_count = 0

    def _stop(reason: str, *, placement: dict | None = None, canary: bool | None = None) -> dict[str, Any]:
        _set_state(STATE_STOPPED)
        _step(steps, "stopped", reason=reason)
        result = RecoveryResult(
            ok=False,
            outcome=OUTCOME_STOPPED,
            state=STATE_STOPPED,
            reason=reason,
            loss_phase=loss_phase,
            failed_endpoint=failed_key,
            failed_name=failed_name,
            quarantined_endpoints=quarantined_endpoints(),
            reload_count=reload_count,
            canary_passed=canary,
            accepting_requests=False,
            placement=placement,
            diagnostics=diagnostics,
            conversation_handoff=handoff.as_dict(),
            steps=list(steps),
            detection_ms=detection_ms,
            restoration_ms=round((clock() - t0) * 1000.0, 3),
            engine_switched=False,
            user_request_replayed=False,
            core_profile=core.as_dict() if hasattr(core, "as_dict") else None,
        )
        payload = result.as_dict()
        with _lock:
            _machine_state["last_result"] = payload
        return payload

    # The worker-state registry owns this budget. Probes and callers only
    # observe it; exactly one recovery run may claim it.
    recovery_claim = worker_states.claim_recovery_attempt(
        failed_key,
        detail=f"recovery:{loss_phase}",
    )
    if recovery_claim is None:
        return _stop(
            f"recovery attempts exhausted for {failed_key}; worker remains "
            "quarantined until explicit requalification."
        )
    _step(
        steps,
        "recovery_attempt_claimed",
        endpoint=failed_key,
        attempt=recovery_claim.get("recovery_attempts"),
        max_attempts=recovery_claim.get("max_recovery_attempts"),
    )

    # 4) Remaining capacity on validated core (failed peer excluded)
    _set_state(STATE_CHECKING_CAPACITY)
    remaining = _remaining_core_endpoints(core, failed_key, active_endpoints)
    _step(steps, "checking_capacity", remaining_endpoints=list(remaining))

    if not remaining:
        return _stop(
            "insufficient capacity: no remaining validated core endpoints after quarantine "
            f"(failed={failed_key}). Restore a core peer or reduce model size; "
            "engine will not switch to Ollama."
        )

    capacity: dict[str, Any]
    if deps.check_capacity is not None:
        try:
            capacity = dict(
                _call_bounded(
                    deps.check_capacity,
                    timeout_seconds=deps.step_timeout_seconds,
                    step="check_capacity",
                    kwargs={
                        "endpoints": remaining,
                        "devices": devices or [],
                        "model_path": model_path,
                        "model_id": model_id,
                        "ctx": ctx,
                        "required_weight_mib": required_weight_mib,
                        "core_profile": core,
                    },
                )
            )
        except Exception as exc:  # noqa: BLE001
            capacity = {"ok": False, "error": f"capacity check failed: {exc}"}
    else:
        # Fail closed without a capacity probe in production wiring.
        capacity = {
            "ok": False,
            "error": "check_capacity dependency not wired",
        }

    if not capacity.get("ok"):
        err = capacity.get("error") or capacity.get("reason") or "capacity check failed"
        return _stop(
            f"insufficient capacity after quarantining {failed_key}: {err}. "
            "Stop accepting requests; engine will not switch to Ollama; "
            "do not auto-replay the user prompt."
        )

    # 5) Recalculate placement
    if deps.recalculate_placement is not None:
        try:
            placement = dict(
                _call_bounded(
                    deps.recalculate_placement,
                    timeout_seconds=deps.step_timeout_seconds,
                    step="recalculate_placement",
                    kwargs={
                        "endpoints": remaining,
                        "devices": devices or [],
                        "model_path": model_path,
                        "model_id": model_id,
                        "ctx": ctx,
                        "core_profile": core,
                    },
                )
            )
        except Exception as exc:  # noqa: BLE001
            placement = {"ok": False, "error": f"placement recalculation failed: {exc}"}
    else:
        placement = {"ok": False, "error": "recalculate_placement dependency not wired"}

    if not placement.get("ok"):
        err = placement.get("error") or "placement recalculation failed"
        return _stop(
            f"placement recalculation failed for core {list(remaining)}: {err}",
            placement=placement,
        )

    _set_state(STATE_PLACEMENT_RECALCULATED)
    _step(
        steps,
        "placement_recalculated",
        tensor_split=placement.get("tensor_split"),
        endpoints=list(remaining),
    )

    # 6) Bounded coordinator reload (≤1)
    if deps.reload_coordinator is not None:
        # Claim before invoking an untrusted hook so timeout/exception paths
        # cannot accidentally restore the session reload budget.
        with _lock:
            session_reloads = int(_machine_state["reload_count_session"] or 0)
            if session_reloads < MAX_CORE_RELOADS:
                _machine_state["reload_count_session"] = session_reloads + 1
                reload_count = 1
        if not reload_count:
            return _stop(
                f"reload budget exhausted (max={MAX_CORE_RELOADS}); refusing further "
                "automatic coordinator restarts. Manual intervention required.",
                placement=placement,
            )
        _set_state(STATE_COORDINATOR_RELOADING)
        _step(steps, "coordinator_reloading", attempt=1, max_attempts=MAX_CORE_RELOADS)
        try:
            reload_result = dict(
                _call_bounded(
                    deps.reload_coordinator,
                    timeout_seconds=deps.reload_timeout_seconds,
                    step="reload_coordinator",
                    kwargs={
                        "endpoints": remaining,
                        "placement": placement,
                        "model_path": model_path,
                        "model_id": model_id,
                        "ctx": ctx,
                        "core_profile": core,
                        "loss_phase": loss_phase,
                    },
                )
            )
        except Exception as exc:  # noqa: BLE001
            reload_result = {"ok": False, "error": f"coordinator reload failed: {exc}"}
        _step(
            steps,
            "coordinator_reload_finished",
            ok=bool(reload_result.get("ok")),
            detail=reload_result.get("message") or reload_result.get("error"),
        )
        if not reload_result.get("ok"):
            err = reload_result.get("error") or reload_result.get("message") or "reload failed"
            return _stop(
                f"coordinator reload failed: {err}. No further automatic reload "
                f"(budget {reload_count}/{MAX_CORE_RELOADS}).",
                placement=placement,
            )
    else:
        return _stop(
            "reload_coordinator dependency not wired; cannot perform clean core reload.",
            placement=placement,
        )

    # 7) Health + placement verify + canary
    _set_state(STATE_CANARY_VALIDATING)
    healthy = False
    if deps.health_check is not None:
        try:
            healthy = bool(
                _call_bounded(
                    deps.health_check,
                    timeout_seconds=deps.step_timeout_seconds,
                    step="health_check",
                )
            )
        except Exception as exc:  # noqa: BLE001
            healthy = False
            _step(steps, "health_check_error", error=str(exc))
    else:
        _step(steps, "health_check_error", error="health_check dependency not wired")
    _step(steps, "health_check", ok=healthy)
    if not healthy:
        return _stop(
            "post-reload health check failed; service stopped. Fix peers / coordinator "
            "before accepting requests.",
            placement=placement,
            canary=False,
        )

    placement_ok = False
    if deps.verify_placement is not None:
        try:
            placement_ok = bool(
                _call_bounded(
                    deps.verify_placement,
                    timeout_seconds=deps.step_timeout_seconds,
                    step="verify_placement",
                    args=(placement,),
                )
            )
        except Exception as exc:  # noqa: BLE001
            placement_ok = False
            _step(steps, "verify_placement_error", error=str(exc))
    else:
        _step(steps, "verify_placement_error", error="verify_placement dependency not wired")
    _step(steps, "verify_placement", ok=placement_ok)
    if not placement_ok:
        return _stop(
            "post-reload placement verification failed; refusing to accept requests.",
            placement=placement,
            canary=False,
        )

    canary_passed: bool | None = None
    if deps.run_canary is not None:
        try:
            canary = dict(
                _call_bounded(
                    deps.run_canary,
                    timeout_seconds=deps.canary_timeout_seconds,
                    step="run_canary",
                    kwargs={
                        "model_path": model_path,
                        "model_id": model_id,
                        "ctx": ctx,
                        "placement": placement,
                    },
                )
            )
            canary_passed = bool(canary.get("ok"))
            _step(steps, "canary", ok=canary_passed, detail=canary.get("detail"))
        except Exception as exc:  # noqa: BLE001
            canary_passed = False
            _step(steps, "canary_error", error=str(exc))
    else:
        return _stop(
            "run_canary dependency not wired; cannot validate recovery.",
            placement=placement,
            canary=None,
        )

    if not canary_passed:
        return _stop(
            "canary completion failed after core reload; service stopped with actionable "
            "error. User request was not replayed.",
            placement=placement,
            canary=False,
        )

    # 8) Resume
    _set_state(STATE_SERVICE_RESUMED)
    _step(steps, "service_resumed", accepting_requests=True)
    restoration_ms = round((clock() - t0) * 1000.0, 3)
    result = RecoveryResult(
        ok=True,
        outcome=OUTCOME_RESUMED,
        state=STATE_SERVICE_RESUMED,
        reason=None,
        loss_phase=loss_phase,
        failed_endpoint=failed_key,
        failed_name=failed_name,
        quarantined_endpoints=quarantined_endpoints(),
        reload_count=reload_count,
        canary_passed=True,
        accepting_requests=True,
        placement=placement,
        diagnostics=diagnostics,
        conversation_handoff=handoff.as_dict(),
        steps=list(steps),
        detection_ms=detection_ms,
        restoration_ms=restoration_ms,
        engine_switched=False,
        user_request_replayed=False,
        core_profile=core.as_dict() if hasattr(core, "as_dict") else None,
    )
    payload = result.as_dict()
    with _lock:
        _machine_state["last_result"] = payload
    return payload


__all__ = [
    "MAX_CORE_RELOADS",
    "ENGINE_ID",
    "LOSS_LOAD_TIME",
    "LOSS_MID_GENERATION",
    "OUTCOME_RESUMED",
    "OUTCOME_STOPPED",
    "STATE_IDLE",
    "STATE_WORKER_FAILED",
    "STATE_GENERATION_INTERRUPTED",
    "STATE_DIAGNOSTICS_CAPTURED",
    "STATE_WORKER_QUARANTINED",
    "STATE_CHECKING_CAPACITY",
    "STATE_PLACEMENT_RECALCULATED",
    "STATE_COORDINATOR_RELOADING",
    "STATE_CANARY_VALIDATING",
    "STATE_SERVICE_RESUMED",
    "STATE_STOPPED",
    "ConversationHandoff",
    "RecoveryDeps",
    "RecoveryResult",
    "handle_worker_loss",
    "recovery_status",
    "requalify_peer",
    "is_quarantined",
    "quarantined_endpoints",
    "reset_recovery_for_tests",
]
