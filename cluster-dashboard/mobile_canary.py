#!/usr/bin/env python3
"""Pre-deployment mobile canary / evidence preflight.

Before the coordinator loads a full model onto a frozen placement that
includes mobile devices, every selected phone must pass a bounded preflight:

1. Fresh per-device telemetry contract (measured/estimated; stale/unavailable
   fail closed with zero capacity).
2. A live RPC shape/handshake check for the exact endpoint (presence in the
   freshly probed device list).
3. Persisted qualification evidence with explicit passed
   ``small_model_canary`` and ``latency_bandwidth`` gates that are fresh.

Optionally an injected ``canary_runner`` can execute a real bounded small-model
canary (for example the configured ``mobile_canary_model`` helper); its result
is never fabricated.  Missing evidence fails closed.  Failures carry explicit
codes/reasons so the load loop can quarantine/drain the device and replan
without it when automatic fallback is enabled.
"""

from __future__ import annotations

import math
import os
import time
from datetime import datetime, timezone
from typing import Any, Callable, Mapping

import mobile_policy
import mobile_qualification
import mobile_rpc_policy
import mobile_runtime
import mobile_telemetry

DEFAULT_CANARY_EVIDENCE_TTL_S = 7 * 24 * 60 * 60.0
CANARY_EVIDENCE_TTL_ENV_KEYS = (
    "COMPUTE_KOMBINAT_MOBILE_CANARY_EVIDENCE_TTL_S",
    "MOBILE_CANARY_EVIDENCE_TTL_S",
)


def canary_evidence_ttl_s(environ: Mapping[str, Any] | None = None) -> float:
    source = os.environ if environ is None else environ
    for key in CANARY_EVIDENCE_TTL_ENV_KEYS:
        raw = str(source.get(key, "") or "").strip()
        if not raw:
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            break
        if math.isfinite(value) and value > 0:
            return value
        break
    return DEFAULT_CANARY_EVIDENCE_TTL_S


def _epoch(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number) or number <= 0:
            return None
        if number > 10_000_000_000:
            number /= 1000.0
        return number
    text = str(value).strip()
    if not text:
        return None
    try:
        return _epoch(float(text))
    except (TypeError, ValueError):
        pass
    normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def _gate_timestamp(gate: Mapping[str, Any], record: Mapping[str, Any]) -> float | None:
    for container in (gate, gate.get("evidence") if isinstance(gate.get("evidence"), Mapping) else {}, record):
        if not isinstance(container, Mapping):
            continue
        for key in ("observed_at", "timestamp", "evaluated_at", "measured_at", "recorded_at"):
            epoch = _epoch(container.get(key))
            if epoch is not None:
                return epoch
    return None


def _gate_result(
    gate_id: str,
    record: Mapping[str, Any],
    *,
    now: float,
    ttl_s: float,
) -> dict[str, Any]:
    breakdown = mobile_qualification.gate_breakdown(record.get("gates"))
    gate = breakdown.get(gate_id)
    if not isinstance(gate, Mapping):
        return {
            "ok": False,
            "code": "canary_evidence_missing" if gate_id == mobile_qualification.GATE_SMALL_MODEL_CANARY else f"{gate_id}_evidence_missing",
            "reason": f"qualification gate {gate_id} is missing (fail closed)",
            "gate_id": gate_id,
        }
    if not mobile_qualification.gate_passed(gate):
        return {
            "ok": False,
            "code": "canary_failed" if gate_id == mobile_qualification.GATE_SMALL_MODEL_CANARY else f"{gate_id}_failed",
            "reason": (
                f"qualification gate {gate_id} did not pass with evidence "
                f"(status={gate.get('status')!r}, detail={gate.get('detail')!r})"
            ),
            "gate_id": gate_id,
        }
    epoch = _gate_timestamp(gate, record)
    if epoch is None:
        return {
            "ok": False,
            "code": "canary_evidence_stale" if gate_id == mobile_qualification.GATE_SMALL_MODEL_CANARY else f"{gate_id}_evidence_stale",
            "reason": f"qualification gate {gate_id} has no observation timestamp; freshness cannot be verified",
            "gate_id": gate_id,
        }
    age = max(0.0, now - epoch)
    if epoch > now + 30.0 or age > ttl_s:
        return {
            "ok": False,
            "code": "canary_evidence_stale" if gate_id == mobile_qualification.GATE_SMALL_MODEL_CANARY else f"{gate_id}_evidence_stale",
            "reason": (
                f"qualification gate {gate_id} evidence is stale "
                f"(age {age:.0f}s, max {ttl_s:.0f}s)"
            ),
            "gate_id": gate_id,
            "age_s": age,
        }
    return {
        "ok": True,
        "code": "",
        "reason": str(gate.get("detail") or f"{gate_id} passed"),
        "gate_id": gate_id,
        "age_s": round(age, 3),
        "evidence": dict(gate.get("evidence") or {}),
        "observed_at": gate.get("observed_at") or gate.get("timestamp"),
    }


def _placement_row_for_endpoint(placement: Any, endpoint: str) -> dict[str, Any]:
    rows: list[Any] = []
    if isinstance(placement, Mapping):
        for key in ("predicted_devices", "devices"):
            value = placement.get(key)
            if isinstance(value, (list, tuple)):
                rows.extend(value)
    elif isinstance(placement, (list, tuple)):
        rows.extend(placement)
    target = mobile_runtime._normalize_endpoint(endpoint)
    for raw in rows:
        if isinstance(raw, Mapping):
            if mobile_runtime._row_endpoint(raw) == target:
                return dict(raw)
    return {}


def qualification_gates_fresh(
    record: Mapping[str, Any] | None,
    *,
    now: float | None = None,
    environ: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate persisted canary+latency gates and their freshness (fail closed)."""
    current = time.time() if now is None else float(now)
    ttl_s = canary_evidence_ttl_s(environ)
    if not isinstance(record, Mapping) or not mobile_qualification.record_is_qualified(record):
        return {"ok": False, "code": "mobile_worker_not_qualified", "reason": "qualification record is not valid/active", "gates": {}}
    if record.get("gates") is None:
        return {"ok": False, "code": "mobile_worker_not_qualified", "reason": "qualification lacks required canary/latency gates (fail closed)", "gates": {}}
    gate_results = {
        mobile_qualification.GATE_SMALL_MODEL_CANARY: _gate_result(
            mobile_qualification.GATE_SMALL_MODEL_CANARY, record, now=current, ttl_s=ttl_s
        ),
        mobile_qualification.GATE_LATENCY_BANDWIDTH: _gate_result(
            mobile_qualification.GATE_LATENCY_BANDWIDTH, record, now=current, ttl_s=ttl_s
        ),
    }
    for gate_result in gate_results.values():
        if not gate_result.get("ok"):
            return {
                "ok": False,
                "code": str(gate_result.get("code") or "mobile_worker_not_qualified"),
                "reason": str(gate_result.get("reason") or "qualification gate failed"),
                "gates": gate_results,
            }
    return {"ok": True, "code": "", "reason": "canary and latency gates passed and fresh", "gates": gate_results}


def run_mobile_model_canary(
    endpoint: str,
    config: Mapping[str, Any] | None = None,
    *,
    environ: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Optional bounded small-model canary using a configured local llama-cli.

    Returns ``None`` when no dedicated canary model is configured so the load
    path uses the safe evidence preflight instead.  When configured, failures
    are explicit and never fabricated.
    """
    import shutil
    import subprocess
    from pathlib import Path

    source = os.environ if environ is None else environ
    settings = mobile_policy.policy_settings(environ)
    cfg = dict(config or {})
    model_spec = str(
        cfg.get("mobile_canary_model")
        or settings.get("mobile_canary_model")
        or ""
    ).strip()
    if not model_spec:
        return None
    try:
        context = int(
            cfg.get("mobile_canary_context")
            or settings.get("mobile_canary_context")
            or 512
        )
    except (TypeError, ValueError):
        context = 512
    model_path = Path(model_spec).expanduser()
    if not model_path.is_file():
        return {
            "ok": False,
            "mode": "small_model_canary",
            "model": model_spec,
            "error": f"configured mobile canary model does not exist: {model_path}",
        }
    executable = None
    for key in ("COMPUTE_KOMBINAT_LLAMA_CLI", "LLAMA_CLI", "LOCAL_LLAMA_CLI"):
        raw = str(source.get(key, "") or "").strip()
        if raw:
            executable = raw
            break
    if not executable:
        executable = shutil.which("llama-cli") or shutil.which("llama-cli.exe")
    if not executable:
        return {
            "ok": False,
            "mode": "small_model_canary",
            "model": str(model_path),
            "error": "no llama-cli executable configured for mobile canary",
        }
    try:
        timeout = float(
            cfg.get("timeout_s")
            or os.environ.get("COMPUTE_KOMBINAT_MOBILE_CANARY_TIMEOUT_S", "60")
            or "60"
        )
    except (TypeError, ValueError):
        timeout = 60.0
    timeout = max(5.0, min(timeout, 120.0))
    cmd = [
        str(executable),
        "--rpc",
        mobile_runtime._normalize_endpoint(endpoint),
        "-m",
        str(model_path),
        "-c",
        str(max(64, context)),
        "-n",
        "4",
        "-p",
        "Hello",
        "--single-turn",
        "--no-warmup",
        "--seed",
        "1",
        "--temp",
        "0",
    ]
    started = time.time()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "ok": False,
            "mode": "small_model_canary",
            "model": str(model_path),
            "endpoint": mobile_runtime._normalize_endpoint(endpoint),
            "error": f"mobile canary execution failed: {type(exc).__name__}: {exc}",
        }
    duration_ms = round((time.time() - started) * 1000.0, 3)
    output = (proc.stdout or "").strip()
    ok = proc.returncode == 0 and bool(output)
    return {
        "ok": ok,
        "mode": "small_model_canary",
        "model": str(model_path),
        "endpoint": mobile_runtime._normalize_endpoint(endpoint),
        "context": max(64, context),
        "returncode": proc.returncode,
        "duration_ms": duration_ms,
        "output_tokens": len(output.split()) if ok else 0,
        "source": "bounded_llama_cli_canary",
        "error": None if ok else (
            (proc.stderr or "").strip()[:300]
            or ("canary returned no completion output" if proc.returncode == 0 else f"canary exited {proc.returncode}")
        ),
    }


def preflight_mobile_device(
    endpoint: str,
    row: Mapping[str, Any] | None = None,
    *,
    live_endpoints: set[str] | None = None,
    qualification_lookup: Callable[[str], Mapping[str, Any] | None] | None = None,
    canary_runner: Callable[..., Mapping[str, Any]] | None = None,
    environ: Mapping[str, Any] | None = None,
    now: float | None = None,
    canary_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    normalized = mobile_runtime._normalize_endpoint(endpoint)
    current = time.time() if now is None else float(now)
    settings = mobile_policy.policy_settings(environ)
    ttl_s = canary_evidence_ttl_s(environ)
    row_map = dict(row) if isinstance(row, Mapping) else {}
    base_result: dict[str, Any] = {
        "ok": False,
        "endpoint": normalized,
        "mode": "evidence_preflight",
        "checked_at": current,
        "code": "",
        "reason": "",
        "telemetry": None,
        "gates": {},
        "live_rpc": None,
        "canary_runner": None,
    }
    if not normalized:
        base_result.update(code="invalid_endpoint", reason="mobile endpoint is missing")
        return base_result

    # 1) Fresh telemetry contract.
    contract = mobile_telemetry.memory_contract(
        row_map,
        now=current,
        ttl_s=float(settings.get("mobile_telemetry_ttl_s") or 45.0),
    )
    base_result["telemetry"] = {
        "telemetry_quality": contract.get("telemetry_quality"),
        "allocatable_memory": contract.get("allocatable_memory"),
        "observed_at": contract.get("observed_at"),
        "reason": contract.get("telemetry_quality_reason"),
    }
    quality = contract.get("telemetry_quality")
    if quality == mobile_telemetry.QUALITY_STALE:
        base_result.update(
            code=mobile_rpc_policy.MOBILE_STALE_TELEMETRY_CODE,
            reason=f"stale telemetry for {normalized}: {contract.get('telemetry_quality_reason') or 'stale'}",
        )
        return base_result
    if (
        quality not in {mobile_telemetry.QUALITY_MEASURED, mobile_telemetry.QUALITY_ESTIMATED}
        or contract.get("allocatable_memory") is None
        or float(contract.get("allocatable_memory") or 0.0) <= 0
    ):
        base_result.update(
            code=mobile_rpc_policy.MOBILE_TELEMETRY_UNAVAILABLE_CODE,
            reason=(
                f"unavailable telemetry for {normalized}: "
                f"{contract.get('telemetry_quality_reason') or 'allocatable memory missing'}"
            ),
        )
        return base_result

    # 2) Live RPC shape/handshake evidence.
    live_ok: bool | None = None
    live_detail = ""
    if live_endpoints is not None:
        normalized_live = {
            mobile_runtime._normalize_endpoint(ep) for ep in live_endpoints if str(ep or "").strip()
        }
        live_ok = normalized in normalized_live
        live_detail = (
            f"endpoint present in live RPC device list"
            if live_ok
            else "endpoint absent from live RPC device list"
        )
    else:
        for key in ("live_rpc_ok", "rpc_probe_ok", "handshake_ok"):
            if key in row_map and row_map.get(key) is not None:
                live_ok = bool(row_map.get(key))
                live_detail = f"{key}={live_ok}"
                break
        if live_ok is None and row_map.get("rpc_status") is not None:
            status = str(row_map.get("rpc_status") or "").strip().lower()
            live_ok = status not in {"handshake_failed", "offline", "failed", "error"}
            live_detail = f"rpc_status={status}"
    base_result["live_rpc"] = {"ok": live_ok, "detail": live_detail}
    if live_ok is not True:
        base_result.update(
            code="live_rpc_evidence_missing" if live_ok is None else "worker_handshake_failed",
            reason=(
                f"live RPC handshake/shape evidence missing for {normalized} (fail closed)"
                if live_ok is None
                else f"worker handshake failed for {normalized}: {live_detail}"
            ),
        )
        return base_result

    # 3) Persisted qualification gates (canary + latency, fresh, evidence).
    record: Mapping[str, Any] | None = None
    if qualification_lookup is not None:
        try:
            record = qualification_lookup(normalized)
        except Exception:  # noqa: BLE001 - fail closed
            record = None
    if record is None:
        record = mobile_qualification.get_qualification(normalized)
    if record is None and isinstance(row_map.get("qualification"), Mapping):
        record = row_map.get("qualification")
    if not isinstance(record, Mapping):
        base_result.update(
            code="mobile_worker_not_qualified",
            reason=f"mobile worker {normalized} has no qualification record (fail closed)",
        )
        return base_result
    base_result["qualification"] = {
        "qualified": mobile_qualification.record_is_qualified(record),
        "qualified_at": record.get("qualified_at"),
        "revoked": bool(record.get("revoked")),
        "gates_passed": mobile_qualification.gates_all_passed(record.get("gates")),
    }
    if record.get("gates") is None:
        base_result.update(
            code="mobile_worker_not_qualified",
            reason=(
                f"mobile worker {normalized} qualification lacks required canary/latency gates "
                "(fail closed)"
            ),
        )
        return base_result
    gate_results = {
        mobile_qualification.GATE_SMALL_MODEL_CANARY: _gate_result(
            mobile_qualification.GATE_SMALL_MODEL_CANARY, record, now=current, ttl_s=ttl_s
        ),
        mobile_qualification.GATE_LATENCY_BANDWIDTH: _gate_result(
            mobile_qualification.GATE_LATENCY_BANDWIDTH, record, now=current, ttl_s=ttl_s
        ),
    }
    base_result["gates"] = gate_results
    for gate_result in gate_results.values():
        if not gate_result.get("ok"):
            base_result.update(
                code=str(gate_result.get("code") or "mobile_worker_not_qualified"),
                reason=str(gate_result.get("reason") or "mobile qualification gate failed"),
            )
            return base_result
    if not mobile_qualification.record_is_qualified(record):
        base_result.update(
            code="mobile_worker_not_qualified",
            reason=f"mobile worker {normalized} qualification record is not valid/active",
        )
        return base_result

    # 4) Optional real bounded small-model canary helper.
    runner_mode = "evidence_preflight"
    if canary_runner is not None:
        config = dict(canary_config or {})
        if not config:
            config = {
                "mobile_canary_size": settings.get("mobile_canary_size"),
                "mobile_canary_model": settings.get("mobile_canary_model"),
                "mobile_canary_context": settings.get("mobile_canary_context"),
            }
        try:
            try:
                result = canary_runner(normalized, config)
            except TypeError:
                result = canary_runner(normalized)
        except Exception as exc:  # noqa: BLE001 - failure is structured
            result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        if result is None:
            base_result["canary_runner"] = {"run": False, "mode": "evidence_preflight"}
        elif isinstance(result, Mapping):
            runner_map = dict(result)
            base_result["canary_runner"] = runner_map
            if not runner_map.get("ok"):
                base_result.update(
                    code="mobile_canary_failed",
                    reason=(
                        f"mobile small-model canary failed for {normalized}: "
                        f"{runner_map.get('error') or runner_map.get('reason') or 'no completion returned'}"
                    ),
                )
                return base_result
            runner_mode = str(runner_map.get("mode") or "small_model_canary")
        else:
            base_result["canary_runner"] = {"ok": bool(result)}
            if not bool(result):
                base_result.update(
                    code="mobile_canary_failed",
                    reason=f"mobile small-model canary failed for {normalized}",
                )
                return base_result
            runner_mode = "small_model_canary"

    base_result.update(
        ok=True,
        mode=runner_mode,
        code="",
        reason=(
            f"mobile preflight passed ({runner_mode}) for {normalized}: fresh telemetry "
            f"{quality}, live RPC shape verified, canary/latency qualification gates fresh"
        ),
    )
    return base_result


def preflight_mobile_placement(
    placement: Any,
    *,
    live_endpoints: set[str] | None = None,
    live_devices: list[Mapping[str, Any]] | None = None,
    qualification_lookup: Callable[[str], Mapping[str, Any] | None] | None = None,
    canary_runner: Callable[..., Mapping[str, Any]] | None = None,
    environ: Mapping[str, Any] | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    current = time.time() if now is None else float(now)
    mobile_items = mobile_runtime.placement_mobile_endpoints(placement)
    if not mobile_items:
        return {
            "ok": True,
            "required": False,
            "mode": "none",
            "endpoints": [],
            "results": [],
            "failed_endpoints": [],
            "failure_code": "",
            "failure_reason": "",
            "checked_at": current,
        }
    live_set: set[str] | None = None
    if live_devices is not None:
        live_set = set()
        for raw in live_devices:
            if not isinstance(raw, Mapping):
                continue
            if raw.get("online") is False or str(raw.get("worker") or "").lower() == "down":
                continue
            ep = mobile_runtime._row_endpoint(raw)
            if ep:
                live_set.add(ep)
    elif live_endpoints is not None:
        live_set = {mobile_runtime._normalize_endpoint(ep) for ep in live_endpoints if str(ep or "").strip()}
    results = []
    failures = []
    for item in mobile_items:
        endpoint = item["endpoint"]
        row = _placement_row_for_endpoint(placement, endpoint)
        result = preflight_mobile_device(
            endpoint,
            row,
            live_endpoints=live_set,
            qualification_lookup=qualification_lookup,
            canary_runner=canary_runner,
            environ=environ,
            now=current,
        )
        results.append(result)
        if not result.get("ok"):
            failures.append(result)
    first = failures[0] if failures else None
    return {
        "ok": not failures,
        "required": True,
        "mode": "evidence_preflight" if first is None else "failed",
        "endpoints": [item["endpoint"] for item in mobile_items],
        "results": results,
        "failed_endpoints": [str(item.get("endpoint")) for item in failures],
        "failure_code": str((first or {}).get("code") or ""),
        "failure_reason": str((first or {}).get("reason") or ""),
        "failures": failures,
        "checked_at": current,
    }


__all__ = [
    "CANARY_EVIDENCE_TTL_ENV_KEYS",
    "DEFAULT_CANARY_EVIDENCE_TTL_S",
    "canary_evidence_ttl_s",
    "preflight_mobile_device",
    "preflight_mobile_placement",
    "qualification_gates_fresh",
    "run_mobile_model_canary",
]
