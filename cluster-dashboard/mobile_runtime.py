#!/usr/bin/env python3
"""Runtime monitor for mobile worker placement, drain and recovery.

Tracks explicit lifecycle transitions for each mobile endpoint:
``discovered`` -> ``telemetry_ready`` -> ``rpc_qualified`` -> ``planned`` ->
``serving``, with failure side states ``failed`` / ``drained`` /
``quarantined``.  Events are bounded and exposed through the dashboard state
and ``/api/mobile/status``.  No metrics are fabricated: decisions come only
from the supplied fresh telemetry contract and runtime signals.

Automatic recovery requires *fresh* evidence after the failure timestamp
(new telemetry observation, not a stale cached advertisement).
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Mapping

import mobile_policy
import mobile_telemetry
import mobile_rpc_policy

STAGE_DISCOVERED = "discovered"
STAGE_TELEMETRY_READY = "telemetry_ready"
STAGE_RPC_QUALIFIED = "rpc_qualified"
STAGE_PLANNED = "planned"
STAGE_SERVING = "serving"
STAGE_FAILED = "failed"
STAGE_DRAINED = "drained"
STAGE_QUARANTINED = "quarantined"

MAX_EVENTS = 500


def _normalize_endpoint(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    host, sep, port = text.rpartition(":")
    if not sep or not port.isdigit():
        return text.lower()
    host = host.strip().strip("[]").lower()
    if host == "localhost":
        host = "127.0.0.1"
    return f"{host}:{int(port)}"


def _row_endpoint(row: Mapping[str, Any] | str | None) -> str:
    if isinstance(row, str):
        return _normalize_endpoint(row)
    if not isinstance(row, Mapping):
        return ""
    endpoint = row.get("endpoint")
    if not endpoint:
        endpoints = row.get("endpoints")
        if isinstance(endpoints, Mapping):
            endpoint = endpoints.get("rpc") or endpoints.get("lan") or endpoints.get("tailscale")
    if not endpoint:
        ip = row.get("ip") or row.get("host")
        port = row.get("port")
        if ip and port:
            endpoint = f"{ip}:{port}"
    return _normalize_endpoint(endpoint or row.get("rpc_endpoint") or "")


def _row_device_id(row: Mapping[str, Any] | str | None, endpoint: str = "") -> str:
    if isinstance(row, Mapping):
        for key in ("device_id", "worker_id", "device_key", "id", "name"):
            value = str(row.get(key) or "").strip()
            if value:
                return value
    return endpoint


class MobileRuntimeMonitor:
    def __init__(self, *, max_events: int = MAX_EVENTS) -> None:
        self._lock = threading.RLock()
        self._devices: dict[str, dict[str, Any]] = {}
        self._events: deque[dict[str, Any]] = deque(maxlen=max_events)

    def reset(self) -> None:
        with self._lock:
            self._devices.clear()
            self._events.clear()

    def _event(self, kind: str, endpoint: str, **fields: Any) -> None:
        row = {
            "at": time.time(),
            "type": kind,
            "endpoint": endpoint,
            **{key: value for key, value in fields.items() if value is not None},
        }
        self._events.append(row)

    def _entry(self, endpoint: str, device_id: str | None = None) -> dict[str, Any]:
        key = _normalize_endpoint(endpoint)
        entry = self._devices.get(key)
        if entry is None:
            entry = {
                "endpoint": key,
                "device_id": device_id or key,
                "stage": STAGE_DISCOVERED,
                "state": STAGE_DISCOVERED,
                "unavailable": False,
                "quarantined": False,
                "drained": False,
                "failed": False,
                "reason": "",
                "code": "",
                "phase": None,
                "failure_count": 0,
                "last_failure_at": None,
                "last_failure_reason": "",
                "last_failure_code": "",
                "last_failure_phase": None,
                "last_failure_history": [],
                "planned_at": None,
                "serving_at": None,
                "drained_at": None,
                "recovered_at": None,
                "updated_at": time.time(),
                "last_telemetry_quality": None,
                "last_observed_at": None,
                "last_allocatable_memory": None,
                "recovery_evidence": None,
            }
            self._devices[key] = entry
        if device_id and entry.get("device_id") in {None, "", key}:
            entry["device_id"] = device_id
        return entry

    def note_telemetry(
        self,
        endpoint: str,
        *,
        device_id: str | None = None,
        quality: str | None = None,
        observed_at: str | None = None,
        allocatable_memory: float | None = None,
    ) -> dict[str, Any]:
        key = _normalize_endpoint(endpoint)
        if not key:
            return {}
        with self._lock:
            entry = self._entry(key, device_id)
            entry["last_telemetry_quality"] = quality
            entry["last_observed_at"] = observed_at
            entry["last_allocatable_memory"] = allocatable_memory
            entry["updated_at"] = time.time()
            if entry["stage"] == STAGE_DISCOVERED and quality in {
                mobile_telemetry.QUALITY_MEASURED,
                mobile_telemetry.QUALITY_ESTIMATED,
            }:
                entry["stage"] = STAGE_TELEMETRY_READY
                entry["state"] = STAGE_TELEMETRY_READY
            return dict(entry)

    def note_discovered(self, endpoint: str, *, device_id: str | None = None, source: str | None = None) -> dict[str, Any]:
        key = _normalize_endpoint(endpoint)
        if not key:
            return {}
        with self._lock:
            entry = self._entry(key, device_id)
            if entry["stage"] in {STAGE_DISCOVERED, STAGE_TELEMETRY_READY}:
                entry["stage"] = STAGE_DISCOVERED
                entry["state"] = STAGE_DISCOVERED
            entry["updated_at"] = time.time()
            self._event("discovered", key, device_id=entry.get("device_id"), source=source)
            return dict(entry)

    def note_qualified(self, endpoint: str, *, device_id: str | None = None) -> dict[str, Any]:
        key = _normalize_endpoint(endpoint)
        if not key:
            return {}
        with self._lock:
            entry = self._entry(key, device_id)
            if not entry.get("unavailable"):
                entry["stage"] = STAGE_PLANNED if entry.get("planned_at") else STAGE_RPC_QUALIFIED
                entry["state"] = entry["stage"]
            entry["updated_at"] = time.time()
            self._event("rpc_qualified", key, device_id=entry.get("device_id"))
            return dict(entry)

    def note_planned(self, placement_or_endpoints: Any, *, phase: str = "planned") -> dict[str, Any]:
        endpoints = _placement_mobile_endpoints(placement_or_endpoints)
        now = time.time()
        with self._lock:
            for item in endpoints:
                key = _normalize_endpoint(item.get("endpoint"))
                if not key:
                    continue
                entry = self._entry(key, item.get("device_id"))
                entry["planned_at"] = now
                entry["phase"] = phase
                if not entry.get("unavailable"):
                    entry["stage"] = STAGE_PLANNED
                    entry["state"] = STAGE_PLANNED
                entry["updated_at"] = now
                self._event("planned", key, device_id=entry.get("device_id"), phase=phase)
        return {"ok": True, "endpoints": [item.get("endpoint") for item in endpoints]}

    def note_serving(self, placement_or_endpoints: Any) -> dict[str, Any]:
        endpoints = _placement_mobile_endpoints(placement_or_endpoints)
        now = time.time()
        with self._lock:
            for item in endpoints:
                key = _normalize_endpoint(item.get("endpoint"))
                if not key:
                    continue
                entry = self._entry(key, item.get("device_id"))
                entry["serving_at"] = now
                entry["phase"] = "serving"
                if not entry.get("unavailable"):
                    entry["stage"] = STAGE_SERVING
                    entry["state"] = STAGE_SERVING
                entry["updated_at"] = now
                self._event("serving", key, device_id=entry.get("device_id"))
        return {"ok": True, "endpoints": [item.get("endpoint") for item in endpoints]}

    def mark_failed(
        self,
        endpoint: str,
        *,
        reason: str,
        code: str = "mobile_worker_failed",
        phase: str = "load",
        device_id: str | None = None,
        temporarily: bool = True,
        quarantine: bool = False,
    ) -> dict[str, Any]:
        key = _normalize_endpoint(endpoint)
        if not key:
            return {}
        now = time.time()
        with self._lock:
            entry = self._entry(key, device_id)
            entry["stage"] = STAGE_QUARANTINED if quarantine else STAGE_FAILED
            entry["state"] = entry["stage"]
            entry["failed"] = True
            entry["unavailable"] = True
            entry["quarantined"] = bool(quarantine)
            entry["drained"] = False
            entry["temporarily_unavailable"] = bool(temporarily)
            entry["reason"] = str(reason)
            entry["code"] = str(code)
            entry["phase"] = phase
            entry["failure_count"] = int(entry.get("failure_count") or 0) + 1
            entry["last_failure_at"] = now
            entry["last_failure_reason"] = str(reason)
            entry["last_failure_code"] = str(code)
            entry["last_failure_phase"] = phase
            entry["recovered_at"] = None
            entry["recovery_evidence"] = None
            history = list(entry.get("last_failure_history") or [])
            history.append(
                {
                    "at": now,
                    "reason": str(reason),
                    "code": str(code),
                    "phase": phase,
                    "quarantined": bool(quarantine),
                }
            )
            entry["last_failure_history"] = history[-20:]
            entry["updated_at"] = now
            self._event(
                "failed",
                key,
                device_id=entry.get("device_id"),
                reason=str(reason),
                code=str(code),
                phase=phase,
                quarantined=bool(quarantine),
            )
            return dict(entry)

    def mark_drained(
        self,
        endpoint: str,
        *,
        reason: str,
        code: str = mobile_rpc_policy.MOBILE_DRAINED_CODE,
        phase: str = "runtime",
        device_id: str | None = None,
    ) -> dict[str, Any]:
        key = _normalize_endpoint(endpoint)
        if not key:
            return {}
        now = time.time()
        with self._lock:
            entry = self._entry(key, device_id)
            entry["stage"] = STAGE_DRAINED
            entry["state"] = STAGE_DRAINED
            entry["drained"] = True
            entry["failed"] = False
            entry["unavailable"] = True
            entry["quarantined"] = False
            entry["temporarily_unavailable"] = True
            entry["reason"] = str(reason)
            entry["code"] = str(code)
            entry["phase"] = phase
            entry["drained_at"] = now
            entry["last_failure_at"] = now
            entry["last_failure_reason"] = str(reason)
            entry["last_failure_code"] = str(code)
            entry["last_failure_phase"] = phase
            entry["recovered_at"] = None
            entry["recovery_evidence"] = None
            entry["updated_at"] = now
            self._event(
                "drained",
                key,
                device_id=entry.get("device_id"),
                reason=str(reason),
                code=str(code),
                phase=phase,
            )
            return dict(entry)

    def recover(
        self,
        endpoint: str,
        *,
        evidence: Mapping[str, Any] | None = None,
        fresh: bool = False,
        device_id: str | None = None,
    ) -> dict[str, Any]:
        """Clear temporary failure/drain only with fresh evidence."""
        key = _normalize_endpoint(endpoint)
        if not key:
            return {}
        now = time.time()
        with self._lock:
            entry = self._entry(key, device_id)
            if not entry.get("unavailable") and not entry.get("failed") and not entry.get("drained"):
                return dict(entry)
            if not fresh:
                entry["recovery_rejected"] = "fresh evidence required"
                return dict(entry)
            was_quarantined = bool(entry.get("quarantined"))
            entry["unavailable"] = False
            entry["failed"] = False
            entry["drained"] = False
            entry["quarantined"] = False
            entry["temporarily_unavailable"] = False
            entry["stage"] = STAGE_TELEMETRY_READY
            entry["state"] = STAGE_TELEMETRY_READY
            entry["recovered_at"] = now
            entry["recovery_evidence"] = dict(evidence) if isinstance(evidence, Mapping) else None
            entry["updated_at"] = now
            self._event(
                "recovered",
                key,
                device_id=entry.get("device_id"),
                was_quarantined=was_quarantined,
                evidence=dict(evidence) if isinstance(evidence, Mapping) else None,
            )
            return dict(entry)

    def is_excluded(self, endpoint_or_row: Any) -> bool:
        endpoint = _row_endpoint(endpoint_or_row) if not isinstance(endpoint_or_row, str) else _normalize_endpoint(endpoint_or_row)
        if not endpoint:
            return False
        with self._lock:
            entry = self._devices.get(endpoint)
            return bool(entry and entry.get("unavailable"))

    def exclusion_info(self, endpoint_or_row: Any) -> dict[str, Any] | None:
        endpoint = _row_endpoint(endpoint_or_row) if not isinstance(endpoint_or_row, str) else _normalize_endpoint(endpoint_or_row)
        if not endpoint:
            return None
        with self._lock:
            entry = self._devices.get(endpoint)
            if not entry or not entry.get("unavailable"):
                return None
            return {
                "endpoint": entry.get("endpoint"),
                "device_id": entry.get("device_id"),
                "state": entry.get("state"),
                "stage": entry.get("stage"),
                "code": entry.get("code") or mobile_rpc_policy.MOBILE_DRAINED_CODE,
                "reason": entry.get("reason") or "mobile worker temporarily unavailable",
                "phase": entry.get("phase"),
                "quarantined": bool(entry.get("quarantined")),
                "drained": bool(entry.get("drained")),
                "failed": bool(entry.get("failed")),
                "since": entry.get("drained_at") or entry.get("last_failure_at"),
            }

    def clear_endpoint(self, endpoint: str) -> bool:
        key = _normalize_endpoint(endpoint)
        with self._lock:
            return self._devices.pop(key, None) is not None

    def evaluate_rows(
        self,
        rows: list[Mapping[str, Any]] | None,
        *,
        active_endpoints: set[str] | None = None,
        active_placement: bool = False,
        phase: str = "runtime",
        now: float | None = None,
        environ: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        current = time.time() if now is None else float(now)
        settings = mobile_policy.policy_settings(environ)
        pressure_mib = float(settings.get("mobile_runtime_pressure_mib") or 256.0)
        ttl_s = float(settings.get("mobile_telemetry_ttl_s") or 45.0)
        active = {_normalize_endpoint(ep) for ep in (active_endpoints or set()) if str(ep or "").strip()}
        for raw in rows or []:
            if not isinstance(raw, Mapping):
                continue
            if not mobile_rpc_policy.is_mobile_row(raw):
                continue
            endpoint = _row_endpoint(raw)
            contract = mobile_telemetry.memory_contract(raw, now=current, ttl_s=ttl_s)
            device_id = _row_device_id(raw, endpoint)
            if endpoint:
                self.note_telemetry(
                    endpoint,
                    device_id=device_id,
                    quality=contract.get("telemetry_quality"),
                    observed_at=contract.get("observed_at"),
                    allocatable_memory=contract.get("allocatable_memory"),
                )
            is_active = bool(active_placement or (endpoint and endpoint in active))
            if not endpoint:
                continue
            quality = contract.get("telemetry_quality")
            with self._lock:
                entry = self._entry(endpoint, device_id)
                fresh_after_failure = bool(
                    contract.get("observed_at_epoch") is not None
                    and entry.get("last_failure_at") is not None
                    and float(contract["observed_at_epoch"]) >= float(entry["last_failure_at"])
                    and quality in {
                        mobile_telemetry.QUALITY_MEASURED,
                        mobile_telemetry.QUALITY_ESTIMATED,
                    }
                )
                live_fresh_evidence = bool(
                    quality in {
                        mobile_telemetry.QUALITY_MEASURED,
                        mobile_telemetry.QUALITY_ESTIMATED,
                    }
                    and (
                        fresh_after_failure
                        or (
                            entry.get("drained")
                            and not entry.get("failed")
                            and not entry.get("quarantined")
                        )
                    )
                )
                if live_fresh_evidence and (
                    entry.get("failed") or entry.get("drained") or entry.get("quarantined")
                ):
                    self.recover(
                        endpoint,
                        evidence={
                            "telemetry_quality": quality,
                            "observed_at": contract.get("observed_at"),
                            "allocatable_memory": contract.get("allocatable_memory"),
                            "source": "live_runtime_evaluation",
                        },
                        fresh=True,
                        device_id=device_id,
                    )
                    entry = self._entry(endpoint, device_id)
            if is_active:
                if quality == mobile_telemetry.QUALITY_STALE:
                    self.mark_drained(
                        endpoint,
                        reason="stale telemetry during active placement",
                        code=mobile_rpc_policy.MOBILE_STALE_TELEMETRY_CODE,
                        phase=phase,
                        device_id=device_id,
                    )
                elif quality == mobile_telemetry.QUALITY_UNAVAILABLE or contract.get("allocatable_memory") is None:
                    # Active verified placements may finish with advisory
                    # telemetry missing; the scheduler still gives zero new
                    # capacity to unavailable telemetry (fail-closed).  Do not
                    # fabricate a drain event from absent metrics.
                    pass
                else:
                    alloc = float(contract.get("allocatable_memory") or 0.0)
                    if alloc < pressure_mib:
                        self.mark_drained(
                            endpoint,
                            reason=(
                                f"allocatable memory pressure: {alloc:.0f} MiB below "
                                f"{pressure_mib:.0f} MiB monitor threshold"
                            ),
                            code="mobile_memory_pressure",
                            phase=phase,
                            device_id=device_id,
                        )
        # Active placement endpoints that disappeared from the observed rows
        # are disconnected workers: drain them for the next placement.
        seen_active: set[str] = set()
        for raw in rows or []:
            if isinstance(raw, Mapping):
                ep = _row_endpoint(raw)
                if ep:
                    seen_active.add(ep)
        if active:
            with self._lock:
                tracked = [
                    dict(entry)
                    for ep, entry in self._devices.items()
                    if ep in active
                    and entry.get("state") in {STAGE_PLANNED, STAGE_SERVING}
                    and ep not in seen_active
                ]
            for entry in tracked:
                self.mark_drained(
                    entry["endpoint"],
                    reason=(
                        f"mobile worker disconnected from active placement ({phase}); "
                        "fresh evidence required before reuse"
                    ),
                    code="worker_disconnected",
                    phase=phase,
                    device_id=entry.get("device_id"),
                )
        return self.snapshot(now=current)

    def snapshot(self, *, now: float | None = None) -> dict[str, Any]:
        current = time.time() if now is None else float(now)
        with self._lock:
            devices = []
            for entry in sorted(self._devices.values(), key=lambda item: str(item.get("endpoint") or "")):
                row = dict(entry)
                row["excluded"] = bool(entry.get("unavailable"))
                row["exclusion_code"] = entry.get("code") if entry.get("unavailable") else ""
                row["exclusion_reason"] = entry.get("reason") if entry.get("unavailable") else ""
                devices.append(row)
            events = list(self._events)
        return {
            "schema_version": 1,
            "observed_at": current,
            "devices": devices,
            "endpoints": {
                str(row.get("endpoint")): dict(row)
                for row in devices
                if row.get("endpoint")
            },
            "excluded_endpoints": [
                str(row.get("endpoint"))
                for row in devices
                if row.get("excluded") and row.get("endpoint")
            ],
            "active_exclusions": {
                str(row.get("endpoint")): {
                    "code": row.get("exclusion_code"),
                    "reason": row.get("exclusion_reason"),
                    "state": row.get("state"),
                    "phase": row.get("phase"),
                    "quarantined": bool(row.get("quarantined")),
                    "drained": bool(row.get("drained")),
                    "failed": bool(row.get("failed")),
                }
                for row in devices
                if row.get("excluded") and row.get("endpoint")
            },
            "counts": {
                stage: sum(1 for row in devices if row.get("state") == stage)
                for stage in (
                    STAGE_DISCOVERED,
                    STAGE_TELEMETRY_READY,
                    STAGE_RPC_QUALIFIED,
                    STAGE_PLANNED,
                    STAGE_SERVING,
                    STAGE_FAILED,
                    STAGE_DRAINED,
                    STAGE_QUARANTINED,
                )
            },
            "events": events[-100:],
            "event_count": len(events),
        }


def _placement_mobile_endpoints(placement_or_endpoints: Any) -> list[dict[str, str]]:
    rows: list[Any] = []
    if isinstance(placement_or_endpoints, Mapping):
        # Only selected/launch devices belong to the mobile placement set.
        # ``excluded`` rows are intentionally not selected (for example phones
        # excluded for memory/capability reasons); treating them as planned
        # made preflight fail and quarantine devices that were never chosen.
        for key in ("predicted_devices", "devices", "selected_devices"):
            value = placement_or_endpoints.get(key)
            if isinstance(value, (list, tuple)):
                rows.extend(value)
    elif isinstance(placement_or_endpoints, (list, tuple, set)):
        rows.extend(placement_or_endpoints)
    else:
        rows.append(placement_or_endpoints)
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for raw in rows:
        if isinstance(raw, str):
            endpoint = _normalize_endpoint(raw)
            device_id = endpoint
            mobile = True
        elif isinstance(raw, Mapping):
            if not (
                mobile_rpc_policy.is_mobile_row(raw)
                or str(raw.get("kind") or "").strip().lower() in {"phone", "unified"}
            ):
                continue
            endpoint = _row_endpoint(raw)
            device_id = _row_device_id(raw, endpoint)
            mobile = True
        else:
            continue
        if not mobile or not endpoint or endpoint in seen:
            continue
        seen.add(endpoint)
        out.append({"endpoint": endpoint, "device_id": device_id})
    return out


def placement_mobile_endpoints(placement_or_endpoints: Any) -> list[dict[str, str]]:
    return _placement_mobile_endpoints(placement_or_endpoints)


_GLOBAL_MONITOR = MobileRuntimeMonitor()


def get_monitor() -> MobileRuntimeMonitor:
    return _GLOBAL_MONITOR


def reset_runtime_monitor_for_tests() -> None:
    _GLOBAL_MONITOR.reset()


def runtime_snapshot(*, now: float | None = None) -> dict[str, Any]:
    return _GLOBAL_MONITOR.snapshot(now=now)


def monitor_is_excluded(endpoint_or_row: Any) -> bool:
    return _GLOBAL_MONITOR.is_excluded(endpoint_or_row)


def monitor_exclusion_info(endpoint_or_row: Any) -> dict[str, Any] | None:
    return _GLOBAL_MONITOR.exclusion_info(endpoint_or_row)


def note_planned(placement_or_endpoints: Any, *, phase: str = "planned") -> dict[str, Any]:
    return _GLOBAL_MONITOR.note_planned(placement_or_endpoints, phase=phase)


def note_serving(placement_or_endpoints: Any) -> dict[str, Any]:
    return _GLOBAL_MONITOR.note_serving(placement_or_endpoints)


def mark_failed(endpoint: str, **kwargs: Any) -> dict[str, Any]:
    return _GLOBAL_MONITOR.mark_failed(endpoint, **kwargs)


def mark_drained(endpoint: str, **kwargs: Any) -> dict[str, Any]:
    return _GLOBAL_MONITOR.mark_drained(endpoint, **kwargs)


def recover(endpoint: str, **kwargs: Any) -> dict[str, Any]:
    return _GLOBAL_MONITOR.recover(endpoint, **kwargs)


def evaluate_rows(rows: list[Mapping[str, Any]] | None, **kwargs: Any) -> dict[str, Any]:
    return _GLOBAL_MONITOR.evaluate_rows(rows, **kwargs)


__all__ = [
    "MAX_EVENTS",
    "MobileRuntimeMonitor",
    "STAGE_DISCOVERED",
    "STAGE_DRAINED",
    "STAGE_FAILED",
    "STAGE_PLANNED",
    "STAGE_QUARANTINED",
    "STAGE_RPC_QUALIFIED",
    "STAGE_SERVING",
    "STAGE_TELEMETRY_READY",
    "evaluate_rows",
    "get_monitor",
    "mark_drained",
    "mark_failed",
    "monitor_exclusion_info",
    "monitor_is_excluded",
    "note_planned",
    "note_serving",
    "placement_mobile_endpoints",
    "recover",
    "reset_runtime_monitor_for_tests",
    "runtime_snapshot",
]
