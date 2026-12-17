#!/usr/bin/env python3
"""Worker watchdog: classify RPC endpoints and track state transitions."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable

import worker_states

# Worker lifecycle states (API values are uppercase strings).
OFFLINE = "OFFLINE"
CONNECTING = "CONNECTING"
HANDSHAKE_FAILED = "HANDSHAKE_FAILED"
READY = "READY"
LOADING = "LOADING"
COMPUTING = "COMPUTING"
DEGRADED = "DEGRADED"
FAILED = "FAILED"
RECOVERING = "RECOVERING"

TERMINAL_BAD = frozenset({OFFLINE, HANDSHAKE_FAILED, FAILED})
_FAILS_BEFORE_FAILED = 3
_RECOVERING_TTL = 8.0

_lock = threading.Lock()
_memory: dict[str, dict[str, Any]] = {}


def parse_host_port(endpoint: str) -> tuple[str, int] | None:
    host, sep, port = endpoint.rpartition(":")
    if not sep or not port.isdigit():
        return None
    return host, int(port)


def reset_watchdog_for_tests() -> None:
    with _lock:
        _memory.clear()
    worker_states.reset_worker_states_for_tests()


def collect_candidates(
    *,
    live: list[dict] | None = None,
    configured: list[str] | None = None,
    rpc_devices: list[dict] | None = None,
    named_endpoints: dict[str, str] | None = None,
) -> list[dict]:
    """Build a deduped list of {name, endpoint} rows to classify."""
    by_ep: dict[str, str] = {}
    for name, endpoint in (named_endpoints or {}).items():
        ep = (endpoint or "").strip()
        if ep:
            by_ep.setdefault(ep, name)
    for row in live or []:
        ep = str(row.get("endpoint") or "").strip()
        if not ep:
            continue
        by_ep.setdefault(ep, str(row.get("name") or ep))
    for ep in configured or []:
        text = ep.strip()
        if not text:
            continue
        by_ep.setdefault(text, text)
    for row in rpc_devices or []:
        ep = str(row.get("endpoint") or "").strip()
        if ep:
            by_ep.setdefault(ep, ep)
    return [{"name": name, "endpoint": endpoint} for endpoint, name in sorted(by_ep.items())]


def _probe_raw_state(
    endpoint: str,
    *,
    port_open: Callable[..., bool],
    list_devices: Callable[[str], list[dict]],
    tcp_timeout: float = 0.9,
) -> tuple[str, str]:
    parsed = parse_host_port(endpoint)
    if not parsed:
        return OFFLINE, "invalid endpoint"
    host, port = parsed
    if not port_open(host, port, tcp_timeout):
        return OFFLINE, "TCP unreachable"
    devices = list_devices(endpoint)
    matching = [d for d in devices if str(d.get("endpoint") or "").strip() == endpoint]
    if not matching and devices:
        matching = devices
    if matching:
        return READY, f"{len(matching)} device(s)"
    return HANDSHAKE_FAILED, "port open but --list-devices failed"


def classify_probe(
    endpoint: str,
    *,
    port_open: Callable[..., bool],
    list_devices: Callable[[str], list[dict]],
    probing: bool = False,
) -> tuple[str, str]:
    """Single-shot classification without transition memory."""
    if probing:
        return CONNECTING, "probe in progress"
    return _probe_raw_state(endpoint, port_open=port_open, list_devices=list_devices)


def _sync_membership_ladder(
    endpoint: str,
    *,
    name: str,
    raw: str,
    detail: str,
    prev: str,
    state: str,
) -> dict[str, Any]:
    """Wire probe / failure outcomes into the inference membership ladder.

    Individual --list-devices success → IndividuallyVerified only (not joint).
    Peer fail from a good watchdog state → Quarantined (bounded recovery elsewhere).
    """
    worker_states.note_discovered(endpoint, name=name)

    if state in {FAILED, DEGRADED} and prev in {
        READY,
        RECOVERING,
        LOADING,
        COMPUTING,
        DEGRADED,
    }:
        return worker_states.apply_peer_failure(
            endpoint,
            reason=f"watchdog {state}: {detail}",
            name=name,
        )

    if raw == READY:
        # Diagnostic only — does not auto-qualify for joint inference.
        return worker_states.sync_from_probe(
            endpoint,
            tcp_ok=True,
            list_devices_ok=True,
            name=name,
            detail=detail or "list-devices ok (diagnostic only)",
        )

    if raw == HANDSHAKE_FAILED:
        return worker_states.sync_from_probe(
            endpoint,
            tcp_ok=True,
            list_devices_ok=False,
            name=name,
            detail=detail,
        )

    if raw == OFFLINE:
        return worker_states.sync_from_probe(
            endpoint,
            tcp_ok=False,
            list_devices_ok=False,
            name=name,
            detail=detail,
        )

    row = worker_states.get_worker(endpoint)
    return row or worker_states.note_discovered(endpoint, name=name)


def _apply_transition(endpoint: str, raw: str, detail: str, now: float) -> tuple[str, str, float | None]:
    with _lock:
        row = dict(_memory.get(endpoint) or {})
        prev = str(row.get("state") or OFFLINE)
        had_prior = endpoint in _memory
        last_ok = row.get("last_ok")
        fails = int(row.get("consecutive_failures") or 0)
        recovering_until = float(row.get("recovering_until") or 0.0)

    if raw == READY:
        fails = 0
        if had_prior and (prev in TERMINAL_BAD or prev == DEGRADED):
            state = RECOVERING
            recovering_until = now + _RECOVERING_TTL
            last_ok = now
        elif prev == RECOVERING and now < recovering_until:
            state = RECOVERING
            last_ok = now
        else:
            state = READY
            recovering_until = 0.0
            last_ok = now
    elif raw == HANDSHAKE_FAILED:
        if prev in {READY, RECOVERING, LOADING, COMPUTING}:
            fails += 1
            state = FAILED if fails >= _FAILS_BEFORE_FAILED else DEGRADED
        else:
            fails = max(fails, 1)
            state = HANDSHAKE_FAILED
    elif raw == OFFLINE:
        if prev in {READY, RECOVERING, LOADING, COMPUTING, DEGRADED}:
            fails += 1
            state = FAILED if fails >= _FAILS_BEFORE_FAILED else DEGRADED
        else:
            fails = 0
            state = OFFLINE
    else:
        state = raw

    with _lock:
        _memory[endpoint] = {
            "state": state,
            "last_ok": last_ok,
            "consecutive_failures": fails,
            "recovering_until": recovering_until,
            "detail": detail,
        }
    return state, detail, last_ok


def _overlay_llama_states(
    rows: list[dict],
    *,
    llama: dict | None,
    inference_active: bool,
) -> None:
    if not llama:
        return
    rpc = str(llama.get("rpc") or "")
    rpc_eps = {part.strip() for part in rpc.split(",") if part.strip()}
    placement = llama.get("placement") if isinstance(llama.get("placement"), dict) else {}
    predicted = placement.get("predicted_devices") or placement.get("devices") or []
    placement_eps = {
        str(item.get("endpoint") or "").strip()
        for item in predicted
        if isinstance(item, dict) and item.get("endpoint")
    }
    running = bool(llama.get("running"))
    ready = bool(llama.get("ready"))
    dep = str((llama.get("deployment") or {}).get("state") or "").upper()
    for row in rows:
        ep = row["endpoint"]
        if ep not in rpc_eps:
            continue
        base = row["state"]
        if ready and ep in placement_eps and base in {OFFLINE, FAILED, DEGRADED}:
            # Verified placement supersedes transient platform probe failures.
            row["state"] = READY
            row["detail"] = "active in verified coordinator placement"
            try:
                if worker_states.is_quarantined(ep):
                    worker_states.requalify(ep, name=str(row.get("name") or ep), detail="verified placement requalification")
                worker_states.note_individually_verified(ep, name=str(row.get("name") or ep), detail="verified placement")
                worker_states.note_jointly_verified(ep, name=str(row.get("name") or ep), detail="verified coordinator placement")
                worker_states.mark_inference_qualified(ep, name=str(row.get("name") or ep), detail="verified coordinator placement")
                updated = worker_states.get_worker(ep)
                if updated:
                    row["membership"] = updated.get("state")
                    row["membership_detail"] = updated.get("detail")
            except (ValueError, RuntimeError):
                pass
            base = READY
        if base not in {READY, RECOVERING, LOADING, COMPUTING, DEGRADED}:
            # A platform TCP probe can be blocked while the already-loaded
            # coordinator still has a verified RPC placement and serves
            # inference. In that case the placement is the stronger signal.
            if not (ready and ep in placement_eps):
                continue
            base = READY
            row["state"] = READY
            row["detail"] = "active in verified coordinator placement"
            try:
                if worker_states.is_quarantined(ep):
                    worker_states.requalify(ep, name=str(row.get("name") or ep), detail="verified placement requalification")
                worker_states.note_individually_verified(ep, name=str(row.get("name") or ep), detail="verified placement")
                worker_states.note_jointly_verified(ep, name=str(row.get("name") or ep), detail="verified coordinator placement")
                worker_states.mark_inference_qualified(ep, name=str(row.get("name") or ep), detail="verified coordinator placement")
                updated = worker_states.get_worker(ep)
                if updated:
                    row["membership"] = updated.get("state")
                    row["membership_detail"] = updated.get("detail")
            except (ValueError, RuntimeError):
                pass
        if inference_active and ready:
            row["state"] = COMPUTING
            row["detail"] = "inference active"
            # Serving only when already InferenceQualified (no skip from joint-only).
            membership = str(row.get("membership") or "")
            if membership in {
                worker_states.INFERENCE_QUALIFIED,
                worker_states.ACTIVE_WORKER,
            }:
                worker_states.mark_active_worker(ep, name=str(row.get("name") or ep))
                updated = worker_states.get_worker(ep)
                if updated:
                    row["membership"] = updated["state"]
                    row["membership_detail"] = updated.get("detail")
        elif running and not ready:
            row["state"] = LOADING
            row["detail"] = "llama-server loading model"
        elif dep in {DEGRADED, FAILED} and base == READY:
            row["state"] = DEGRADED if dep == DEGRADED else FAILED
            row["detail"] = f"deployment {dep.lower()}"
            mem = worker_states.apply_peer_failure(
                ep,
                reason=f"deployment {dep.lower()}",
                name=str(row.get("name") or ep),
            )
            row["membership"] = mem["state"]
            row["membership_detail"] = mem.get("detail")


def build_workers_status(
    candidates: list[dict],
    *,
    port_open: Callable[..., bool],
    list_devices: Callable[[str], list[dict]],
    llama: dict | None = None,
    inference_active: int = 0,
    probing: bool = False,
) -> list[dict]:
    """Classify each worker endpoint and return API rows."""
    now = time.time()
    rows: list[dict] = []
    for item in candidates:
        name = str(item.get("name") or item.get("endpoint") or "")
        endpoint = str(item.get("endpoint") or "").strip()
        if not endpoint:
            continue
        with _lock:
            prev = str((_memory.get(endpoint) or {}).get("state") or OFFLINE)
        if probing:
            raw, detail = CONNECTING, "probe in progress"
        else:
            raw, detail = _probe_raw_state(
                endpoint,
                port_open=port_open,
                list_devices=list_devices,
            )
        state, detail, last_ok = _apply_transition(endpoint, raw, detail, now)
        membership = _sync_membership_ladder(
            endpoint,
            name=name,
            raw=raw,
            detail=detail,
            prev=prev,
            state=state,
        )
        rows.append(
            {
                "name": name,
                "endpoint": endpoint,
                "state": state,
                "detail": detail,
                "last_ok": last_ok,
                "probe_raw": raw,
                "membership": membership.get("state"),
                "membership_detail": membership.get("detail"),
                "platform": membership.get("platform"),
                "mobile": membership.get("mobile"),
                "capabilities": membership.get("capabilities"),
                "resources": membership.get("resources"),
                "qualification": membership.get("qualification"),
                "inference_member": worker_states.is_inference_member(
                    str(membership.get("state") or "")
                ),
            }
        )
    _overlay_llama_states(rows, llama=llama, inference_active=inference_active > 0)
    # Drop internal probe field from API payload.
    for row in rows:
        row.pop("probe_raw", None)
    return rows
