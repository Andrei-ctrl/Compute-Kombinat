#!/usr/bin/env python3
"""Persistent per-device measured mobile worker overhead profiles.

Store path default: ``/var/lib/compute-kombinat/mobile_worker_profiles.json``
(override with ``COMPUTE_KOMBINAT_MOBILE_WORKER_PROFILES_PATH`` or
``MOBILE_WORKER_PROFILES_PATH``).

A profile is only considered measured when it carries a positive
``sample_count`` and non-empty operator evidence.  The conservative default
(4403 MiB Galaxy S23 measurement) is always available for devices without a
valid profile.  Reads of a missing/corrupt file fail safe to the default;
writes are atomic (same-directory temp file + ``os.replace``).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Mapping

DEFAULT_PROFILES_PATH = "/var/lib/compute-kombinat/mobile_worker_profiles.json"
ENV_PATH_KEYS = (
    "COMPUTE_KOMBINAT_MOBILE_WORKER_PROFILES_PATH",
    "MOBILE_WORKER_PROFILES_PATH",
)
SCHEMA_VERSION = 1
DEFAULT_WORKER_OVERHEAD_MIB = 4403.0
DEFAULT_OVERHEAD_SOURCE = "default_measured_galaxy_s23_worker_overhead"
OVERHEAD_ENV_KEYS = (
    "COMPUTE_KOMBINAT_MOBILE_WORKER_OVERHEAD_MIB",
    "MOBILE_WORKER_OVERHEAD_MIB",
)

_lock = threading.RLock()


def profiles_store_path(path: str | os.PathLike[str] | None = None) -> Path:
    if path is not None and str(path).strip():
        return Path(path).expanduser()
    for key in ENV_PATH_KEYS:
        raw = str(os.environ.get(key, "") or "").strip()
        if raw:
            return Path(raw).expanduser()
    return Path(DEFAULT_PROFILES_PATH)


def empty_store() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "updated_at": None,
        "devices": {},
    }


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


def _records(document: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(document, Mapping):
        return {}
    raw = document.get("devices")
    if raw is None:
        raw = document.get("profiles")
    records: dict[str, dict[str, Any]] = {}
    if isinstance(raw, Mapping):
        iterable = raw.items()
    elif isinstance(raw, list):
        iterable = (
            (str(item.get("device_id") or item.get("endpoint") or ""), item)
            for item in raw
            if isinstance(item, Mapping)
        )
    else:
        iterable = ()
    for key, value in iterable:
        if not isinstance(value, Mapping):
            continue
        row = dict(value)
        device_key = str(row.get("device_id") or key or row.get("endpoint") or "").strip()
        if not device_key:
            continue
        row["device_id"] = device_key
        records[device_key] = row
    return records


def load_store(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    resolved = profiles_store_path(path)
    document = empty_store()
    try:
        with _lock:
            raw = resolved.read_text(encoding="utf-8")
        parsed = json.loads(raw)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError, TypeError):
        return document
    if not isinstance(parsed, Mapping):
        return document
    document["schema_version"] = SCHEMA_VERSION
    updated = parsed.get("updated_at")
    document["updated_at"] = updated if isinstance(updated, (int, float, str)) else None
    document["devices"] = _records(parsed)
    return document


def _atomic_write(resolved: Path, document: Mapping[str, Any]) -> Path:
    resolved.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(document, indent=2, sort_keys=True, default=str) + "\n"
    descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{resolved.name}.", suffix=".tmp", dir=str(resolved.parent)
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                pass
        os.replace(str(temp_path), str(resolved))
    except Exception:
        try:
            temp_path.unlink()
        except OSError:
            pass
        raise
    return resolved


def save_store(
    document: Mapping[str, Any] | None,
    path: str | os.PathLike[str] | None = None,
) -> tuple[dict[str, Any], bool]:
    records = _records(document or {})
    updated = (document or {}).get("updated_at") if isinstance(document, Mapping) else None
    out = {
        "schema_version": SCHEMA_VERSION,
        "updated_at": time.time() if updated is None else updated,
        "devices": records,
    }
    try:
        with _lock:
            _atomic_write(profiles_store_path(path), out)
        return out, True
    except (OSError, ValueError, TypeError):
        return out, False


def _number(value: Any, label: str, *, required: bool = False) -> float | None:
    if value is None:
        if required:
            raise ValueError(f"{label} is required")
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite non-negative number")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{label} must be a finite non-negative number")
    return number


def _evidence_present(value: Any) -> bool:
    if isinstance(value, Mapping):
        return bool(value)
    if isinstance(value, (list, tuple)):
        return any(_evidence_present(item) for item in value)
    if isinstance(value, str):
        return bool(value.strip())
    return False


def validate_profile(payload: Mapping[str, Any], *, now: float | None = None) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError("profile payload must be an object")
    device_id = str(payload.get("device_id") or payload.get("id") or "").strip()
    endpoint = _normalize_endpoint(payload.get("endpoint")) or None
    if not device_id and not endpoint:
        raise ValueError("device_id or endpoint is required")
    if not device_id and endpoint:
        device_id = endpoint
    worker_overhead = _number(
        payload.get("worker_overhead_mib", payload.get("worker_overhead")),
        "worker_overhead_mib",
        required=payload.get("peak_overhead_mib") is None,
    )
    peak_overhead = _number(
        payload.get("peak_overhead_mib", payload.get("peak_overhead")),
        "peak_overhead_mib",
        required=worker_overhead is None,
    )
    if worker_overhead is None:
        worker_overhead = peak_overhead
    if peak_overhead is None:
        peak_overhead = worker_overhead
    assert worker_overhead is not None and peak_overhead is not None
    if peak_overhead + 1e-9 < worker_overhead:
        raise ValueError("peak_overhead_mib must be >= worker_overhead_mib")
    confidence = payload.get("confidence", 0.0)
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError("confidence must be a number in [0, 1]")
    confidence_value = float(confidence)
    if not math.isfinite(confidence_value) or not 0.0 <= confidence_value <= 1.0:
        raise ValueError("confidence must be a number in [0, 1]")
    raw_samples = payload.get("sample_count", 0)
    if isinstance(raw_samples, bool) or not isinstance(raw_samples, (int, float)):
        raise ValueError("sample_count must be a non-negative integer")
    if float(raw_samples) != int(raw_samples) or int(raw_samples) < 0:
        raise ValueError("sample_count must be a non-negative integer")
    sample_count = int(raw_samples)
    measured = payload.get("measured", True)
    if not isinstance(measured, bool):
        measured = str(measured).strip().lower() in {"1", "true", "yes", "on", "measured"}
    evidence = payload.get("evidence")
    if measured:
        if sample_count < 1:
            raise ValueError("sample_count must be >= 1 to record a measured mobile profile")
        if not _evidence_present(evidence):
            raise ValueError("evidence is required to record a measured mobile profile")
    elif evidence is not None and not isinstance(evidence, (Mapping, list, tuple, str)):
        raise ValueError("evidence must be a mapping, list or string")
    updated_raw = payload.get("updated_at")
    updated_at = updated_raw if isinstance(updated_raw, (int, float, str)) else (time.time() if now is None else now)
    cycles = payload.get("cycles", payload.get("measurement_cycles"))
    if cycles is not None and not isinstance(cycles, (Mapping, list, tuple, int, float, str)):
        raise ValueError("cycles must be JSON-serializable metadata")
    row: dict[str, Any] = {
        "device_id": device_id,
        "endpoint": endpoint,
        "worker_overhead_mib": round(float(worker_overhead), 3),
        "peak_overhead_mib": round(float(peak_overhead), 3),
        "confidence": round(confidence_value, 4),
        "sample_count": sample_count,
        "measured": measured,
        "updated_at": updated_at,
        "evidence": evidence if evidence is not None else None,
        "source": "operator_measured_profile" if measured else "operator_unmeasured_profile",
    }
    if cycles is not None:
        row["cycles"] = cycles
    for key in ("notes", "operator", "method"):
        if payload.get(key) is not None:
            row[key] = payload.get(key)
    return row


def upsert_profile(
    payload: Mapping[str, Any],
    *,
    path: str | os.PathLike[str] | None = None,
    now: float | None = None,
) -> tuple[dict[str, Any], bool]:
    row = validate_profile(payload, now=now)
    with _lock:
        store = load_store(path)
        devices = dict(store.get("devices") or {})
        devices[row["device_id"]] = row
        saved, ok = save_store(
            {
                "schema_version": SCHEMA_VERSION,
                "updated_at": time.time() if now is None else float(now),
                "devices": devices,
            },
            path,
        )
    _ = saved
    return row, ok


def record_profile(payload: Mapping[str, Any], **kwargs: Any) -> tuple[dict[str, Any], bool]:
    return upsert_profile(payload, **kwargs)


def remove_profile(
    device_id: str,
    *,
    path: str | os.PathLike[str] | None = None,
) -> bool:
    key = str(device_id or "").strip()
    if not key:
        return False
    with _lock:
        store = load_store(path)
        devices = dict(store.get("devices") or {})
        if key not in devices:
            return True
        devices.pop(key, None)
        _saved, ok = save_store(
            {"schema_version": SCHEMA_VERSION, "updated_at": time.time(), "devices": devices},
            path,
        )
    return ok


def profile_is_valid(row: Mapping[str, Any] | None) -> bool:
    if not isinstance(row, Mapping):
        return False
    if row.get("measured") is False:
        return False
    peak = _number(row.get("peak_overhead_mib", row.get("worker_overhead_mib")), "peak")
    worker = _number(row.get("worker_overhead_mib", peak), "worker")
    if peak is None or worker is None or peak < worker:
        return False
    try:
        samples = int(row.get("sample_count") or 0)
    except (TypeError, ValueError):
        return False
    return samples >= 1 and _evidence_present(row.get("evidence"))


def _row_identifiers(row: Mapping[str, Any] | None) -> list[str]:
    if not isinstance(row, Mapping):
        return []
    values: list[str] = []
    def add(value: Any) -> None:
        text = str(value or "").strip()
        if text and text not in values:
            values.append(text)
    for key in (
        "device_id",
        "worker_id",
        "device_key",
        "id",
        "name",
        "endpoint",
        "ip",
    ):
        add(row.get(key))
    endpoint = _normalize_endpoint(row.get("endpoint"))
    if endpoint:
        add(endpoint)
    for nested_key in ("registry", "mdns"):
        nested = row.get(nested_key)
        if isinstance(nested, Mapping):
            for value in _row_identifiers(nested):
                add(value)
    # row keys can be device_id or endpoint
    return values


def lookup_profile(
    row: Mapping[str, Any] | str | None = None,
    *,
    endpoint: str | None = None,
    device_id: str | None = None,
    path: str | os.PathLike[str] | None = None,
) -> dict[str, Any] | None:
    """Find a valid measured profile for a row/device/endpoint."""
    store = load_store(path)
    devices = store.get("devices") or {}
    identifiers: list[str] = []
    if isinstance(row, Mapping):
        identifiers.extend(_row_identifiers(row))
    elif isinstance(row, str) and row.strip():
        identifiers.append(row.strip())
    if device_id:
        identifiers.insert(0, str(device_id).strip())
    if endpoint:
        identifiers.insert(0, _normalize_endpoint(endpoint))
    # Direct device_id key match first.
    for ident in identifiers:
        candidate = devices.get(ident)
        if profile_is_valid(candidate):
            return dict(candidate)
    # Then match declared endpoint or device_id case-insensitively.
    normalized_ids = {_normalize_endpoint(ident) or ident.lower() for ident in identifiers if ident}
    for key, candidate in devices.items():
        if not isinstance(candidate, Mapping) or not profile_is_valid(candidate):
            continue
        key_norm = _normalize_endpoint(key) or str(key).strip().lower()
        endpoint_norm = _normalize_endpoint(candidate.get("endpoint"))
        declared = str(candidate.get("device_id") or "").strip().lower()
        if key_norm in normalized_ids or declared in normalized_ids:
            return dict(candidate)
        if endpoint_norm and endpoint_norm in normalized_ids:
            return dict(candidate)
    return None


def _env_overhead(environ: Mapping[str, Any] | None) -> tuple[float, str] | None:
    source = os.environ if environ is None else environ
    for key in OVERHEAD_ENV_KEYS:
        raw = str(source.get(key, "") or "").strip()
        if not raw:
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return None
        if math.isfinite(value) and value >= 0:
            return value, key
        return None
    return None


def effective_worker_overhead(
    row: Mapping[str, Any] | None = None,
    *,
    environ: Mapping[str, Any] | None = None,
    overhead_margin_mib: float = 0.0,
    now: float | None = None,
    path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Resolve the overhead profile used for one mobile device.

    Precedence: explicit environment override > valid measured device profile
    (peak + margin) > conservative default 4403 MiB (margin not added to the
    already-conservative default measurement).
    """
    del now
    margin = max(0.0, float(overhead_margin_mib or 0.0))
    override = _env_overhead(environ)
    if override is not None:
        value, source = override
        return {
            "worker_overhead_mib": value,
            "peak_overhead_mib": value,
            "overhead_margin_mib": 0.0,
            "overhead_source": source,
            "overhead_source_detail": "environment_override",
            "profile_measured": False,
            "profile_device_id": None,
            "profile_confidence": None,
            "profile_sample_count": 0,
            "profile_updated_at": None,
            "profile": None,
            "default": False,
        }
    profile = lookup_profile(row, path=path)
    if profile is not None:
        peak = float(profile.get("peak_overhead_mib", profile.get("worker_overhead_mib")))
        total = peak + margin
        device_id = str(profile.get("device_id") or "")
        return {
            "worker_overhead_mib": total,
            "peak_overhead_mib": peak,
            "overhead_margin_mib": margin,
            "overhead_source": f"profile:{device_id or 'device'}",
            "overhead_source_detail": "measured_peak_plus_margin",
            "profile_measured": True,
            "profile_device_id": device_id or None,
            "profile_confidence": profile.get("confidence"),
            "profile_sample_count": int(profile.get("sample_count") or 0),
            "profile_updated_at": profile.get("updated_at"),
            "profile": dict(profile),
            "default": False,
        }
    return {
        "worker_overhead_mib": DEFAULT_WORKER_OVERHEAD_MIB,
        "peak_overhead_mib": DEFAULT_WORKER_OVERHEAD_MIB,
        "overhead_margin_mib": 0.0,
        "overhead_source": DEFAULT_OVERHEAD_SOURCE,
        "overhead_source_detail": "conservative_default_unmeasured",
        "profile_measured": False,
        "profile_device_id": None,
        "profile_confidence": 0.0,
        "profile_sample_count": 0,
        "profile_updated_at": None,
        "profile": None,
        "default": True,
    }


def profiles_fingerprint(path: str | os.PathLike[str] | None = None) -> str:
    store = load_store(path)
    canonical = json.dumps(store.get("devices") or {}, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def profiles_api_payload(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    store = load_store(path)
    devices = store.get("devices") or {}
    return {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "path": str(profiles_store_path(path)),
        "updated_at": store.get("updated_at"),
        "profiles": devices,
        "devices": devices,
        "items": list(devices.values()),
        "count": len(devices),
        "default_profile": {
            "worker_overhead_mib": DEFAULT_WORKER_OVERHEAD_MIB,
            "peak_overhead_mib": DEFAULT_WORKER_OVERHEAD_MIB,
            "confidence": 0.0,
            "sample_count": 0,
            "measured": False,
            "source": DEFAULT_OVERHEAD_SOURCE,
        },
        "overhead_margin_mib": 0.0,
        "fingerprint": profiles_fingerprint(path),
    }


__all__ = [
    "DEFAULT_OVERHEAD_SOURCE",
    "DEFAULT_PROFILES_PATH",
    "DEFAULT_WORKER_OVERHEAD_MIB",
    "ENV_PATH_KEYS",
    "OVERHEAD_ENV_KEYS",
    "SCHEMA_VERSION",
    "effective_worker_overhead",
    "empty_store",
    "load_store",
    "lookup_profile",
    "profile_is_valid",
    "profiles_api_payload",
    "profiles_fingerprint",
    "profiles_store_path",
    "record_profile",
    "remove_profile",
    "save_store",
    "upsert_profile",
    "validate_profile",
]
