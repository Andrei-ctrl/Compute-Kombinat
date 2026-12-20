#!/usr/bin/env python3
"""Per-device mobile worker memory telemetry contract.

Pure normalization over values actually advertised by a phone (mDNS TXT,
authenticated worker registry metrics, operator qualification evidence or an
explicit scheduler row).  Missing fields stay ``None`` — nothing is invented.

Contract fields (MiB):
    physical_memory, system_available_memory, worker_rss,
    worker_native_allocations, worker_backend_cache, allocatable_memory,
    observed_at, telemetry_quality

``telemetry_quality`` is one of:
    measured     - explicit ``alloc``/``allocatable`` value from a fresh source
    estimated    - raw available RAM fallback when no explicit alloc exists
    stale        - source marked stale or observation older than TTL
    unavailable  - no usable memory telemetry or source marked unavailable

Scheduling capacity is zero for ``stale``/``unavailable`` and for any missing
``allocatable_memory``.  Explicit ``alloc`` is never replaced with a guessed
number.
"""

from __future__ import annotations

import math
import os
import time
from datetime import datetime, timezone
from typing import Any, Mapping

QUALITY_MEASURED = "measured"
QUALITY_ESTIMATED = "estimated"
QUALITY_STALE = "stale"
QUALITY_UNAVAILABLE = "unavailable"
VALID_QUALITIES = frozenset(
    {QUALITY_MEASURED, QUALITY_ESTIMATED, QUALITY_STALE, QUALITY_UNAVAILABLE}
)
# Mobile allocatable sources that are already worker-side model budgets rather
# than raw system-available RAM.  The coordinator must not subtract the
# historical fixed worker-overhead estimate from these values again.
POST_OVERHEAD_ALLOCATABLE_SOURCES = frozenset(
    {"mdns_txt_alloc", "mdns_txt_ios_usable_ram"}
)

DEFAULT_TELEMETRY_TTL_S = 45.0
TELEMETRY_TTL_ENV_KEYS = (
    "COMPUTE_KOMBINAT_MOBILE_TELEMETRY_TTL_S",
    "MOBILE_TELEMETRY_TTL_S",
)
MAX_FUTURE_SKEW_S = 30.0

_NESTED_CONTAINER_KEYS = (
    "mdns",
    "registry",
    "metrics",
    "txt",
    "memory",
    "resources",
    "qualification",
    "device_memory",
    "record",
    "worker",
    "capabilities",
)

_ALLOC_KEYS = (
    "allocatable_mib",
    "allocatable_memory_mib",
    "allocatable_memory",
    "alloc_mib",
    "alloc",
)
_PHYSICAL_KEYS = (
    "physical_memory_mib",
    "physical_memory",
    "physical_total_mib",
    "memory_total_mib",
    "total_ram_mb",
    "total_ram_mib",
    "ram_total_mb",
    "ram_total_mib",
    "total_mib",
)
_AVAILABLE_KEYS = (
    "system_available_memory_mib",
    "system_available_memory",
    "memory_available_mib",
    "available_mib",
    "ram_available_mib",
    "ram_mb",
    "free_mib",
)
_RSS_KEYS = ("worker_rss_mib", "worker_rss", "rss_mib", "rss")
_NATIVE_KEYS = (
    "worker_native_allocations_mib",
    "worker_native_allocations",
    "native_allocations_mib",
    "native_allocation_mib",
    "native_alloc_mib",
    "native_mib",
    "native",
)
_CACHE_KEYS = (
    "worker_backend_cache_mib",
    "worker_backend_cache",
    "backend_cache_mib",
    "cache_mib",
    "backend_cache",
    "cache",
)
_RESERVE_KEYS = (
    "memory_reserve_mib",
    "reserve_mib",
    "reserve_ram_mib",
    "reserve",
)
_OBSERVED_KEYS = (
    "metrics_observed_at",
    "last_seen",
    "observed_at",
    "measured_at",
    "sampled_at",
    "timestamp",
    "updated_at",
    "last_heartbeat_at",
)


def telemetry_ttl_s(environ: Mapping[str, Any] | None = None) -> float:
    source = os.environ if environ is None else environ
    for key in TELEMETRY_TTL_ENV_KEYS:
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
    return DEFAULT_TELEMETRY_TTL_S


def _nonneg(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            number = float(text)
        except ValueError:
            return None
    elif isinstance(value, (int, float)):
        number = float(value)
    else:
        return None
    if not math.isfinite(number) or number < 0:
        return None
    return number


def _truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {
            "1", "true", "yes", "y", "on", "stale", "expired", "offline", "failed", "unavailable"
        }
    return bool(value)


def _epoch(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number) or number <= 0:
            return None
        # Heuristic: milliseconds since epoch.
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


def _iso(epoch: float | None) -> str | None:
    if epoch is None or not math.isfinite(epoch) or epoch <= 0:
        return None
    try:
        return datetime.fromtimestamp(epoch, timezone.utc).isoformat().replace("+00:00", "Z")
    except (OverflowError, OSError, ValueError):
        return None


def _container_chain(row: Mapping[str, Any] | None) -> list[tuple[str, Mapping[str, Any]]]:
    """Breadth-first mapping containers with source labels, cycle-safe."""
    if not isinstance(row, Mapping):
        return []
    out: list[tuple[str, Mapping[str, Any]]] = [("row", row)]
    seen: set[int] = {id(row)}
    queue: list[tuple[str, Mapping[str, Any]]] = [("row", row)]
    index = 0
    while index < len(queue) and index < 128:
        label, container = queue[index]
        index += 1
        for key in _NESTED_CONTAINER_KEYS:
            nested = container.get(key)
            if isinstance(nested, Mapping) and id(nested) not in seen:
                seen.add(id(nested))
                child_label = key if label == "row" else f"{label}.{key}"
                out.append((child_label, nested))
                queue.append((child_label, nested))
    return out


def _first_from_chain(
    chain: list[tuple[str, Mapping[str, Any]]],
    keys: tuple[str, ...],
) -> tuple[float | None, str | None, str | None]:
    for label, container in chain:
        for key in keys:
            if key not in container or container.get(key) is None:
                continue
            value = _nonneg(container.get(key))
            if value is not None:
                path = key if label == "row" else f"{label}.{key}"
                return value, path, key
    return None, None, None


def _explicit_quality(row: Mapping[str, Any] | None) -> tuple[str | None, bool | None, bool | None]:
    quality: str | None = None
    stale_flag: bool | None = None
    fresh_flag: bool | None = None
    if not isinstance(row, Mapping):
        return quality, stale_flag, fresh_flag
    for label, container in _container_chain(row):
        if quality is None:
            raw = container.get("telemetry_quality") or container.get("memory_quality")
            if isinstance(raw, str) and raw.strip().lower() in VALID_QUALITIES:
                quality = raw.strip().lower()
        if stale_flag is None:
            for key in ("stale", "metrics_stale", "expired"):
                if key in container and container.get(key) is not None:
                    stale_flag = _truthy(container.get(key))
                    break
        if fresh_flag is None and "fresh" in container and container.get("fresh") is not None:
            fresh_flag = _truthy(container.get("fresh"))
        if stale_flag is False and container.get("agent_state") is not None:
            if str(container.get("agent_state")).strip().lower() in {"stale", "offline"}:
                stale_flag = True
        if label in {"mdns", "registry"} and container.get("agent_state") is not None:
            state = str(container.get("agent_state")).strip().lower()
            if state in {"stale", "offline"}:
                stale_flag = True
    return quality, stale_flag, fresh_flag


def _observed_epoch(row: Mapping[str, Any] | None) -> tuple[float | None, str | None]:
    if not isinstance(row, Mapping):
        return None, None
    for label, container in _container_chain(row):
        # Skip nested txt/protocol containers that do not carry telemetry time.
        if label.endswith(".protocol") or ".txt" in label:
            continue
        for key in _OBSERVED_KEYS:
            if key not in container or container.get(key) is None:
                continue
            epoch = _epoch(container.get(key))
            if epoch is not None:
                return epoch, f"{label}.{key}" if label != "row" else key
        age_s = container.get("age_s")
        if isinstance(age_s, (int, float)) and not isinstance(age_s, bool):
            age_value = float(age_s)
            if math.isfinite(age_value) and age_value >= 0:
                return time.time() - age_value, f"{label}.age_s"
    return None, None


def memory_contract(
    row: Mapping[str, Any] | None,
    *,
    now: float | None = None,
    ttl_s: float | None = None,
) -> dict[str, Any]:
    """Return the normalized per-device mobile memory contract.

    No value is fabricated.  Explicit ``alloc`` is preferred; raw available RAM
    is only an ``estimated`` fallback and is reported alongside the basis.
    """
    current = time.time() if now is None else float(now)
    ttl = telemetry_ttl_s() if ttl_s is None else float(ttl_s)
    if isinstance(row, Mapping) and isinstance(row.get("memory_contract"), Mapping):
        stored = dict(row.get("memory_contract") or {})
        if "telemetry_quality" in stored and (
            "allocatable_memory" in stored or "allocatable_basis" in stored
        ):
            quality = str(stored.get("telemetry_quality") or QUALITY_UNAVAILABLE)
            if quality not in VALID_QUALITIES:
                quality = QUALITY_UNAVAILABLE
            observed_epoch_value = _epoch(stored.get("observed_at"))
            age_s = (
                max(0.0, current - observed_epoch_value)
                if observed_epoch_value is not None
                else stored.get("age_s")
            )
            time_stale = bool(
                observed_epoch_value is not None
                and (
                    observed_epoch_value > current + MAX_FUTURE_SKEW_S
                    or current - observed_epoch_value > ttl
                )
            )
            if quality in {QUALITY_MEASURED, QUALITY_ESTIMATED} and time_stale:
                quality = QUALITY_STALE
            if row.get("stale") is True or stored.get("stale") is True:
                quality = QUALITY_STALE
            allocatable = _nonneg(stored.get("allocatable_memory"))
            stored_basis_source = str(
                stored.get("allocatable_basis_source")
                or stored.get("memory_basis_source")
                or ""
            )
            basis = str(stored.get("allocatable_basis") or ("explicit_alloc" if allocatable is not None else "none"))
            if quality in {QUALITY_STALE, QUALITY_UNAVAILABLE}:
                capacity = 0.0
            else:
                capacity = float(allocatable) if allocatable is not None and allocatable > 0 else 0.0
            out = {
                "physical_memory": _nonneg(stored.get("physical_memory")),
                "system_available_memory": _nonneg(stored.get("system_available_memory")),
                "worker_rss": _nonneg(stored.get("worker_rss")),
                "worker_native_allocations": _nonneg(stored.get("worker_native_allocations")),
                "worker_backend_cache": _nonneg(stored.get("worker_backend_cache")),
                "allocatable_memory": allocatable,
                "observed_at": _iso(observed_epoch_value) or stored.get("observed_at"),
                "observed_at_epoch": observed_epoch_value,
                "observed_at_source": stored.get("observed_at_source"),
                "telemetry_quality": quality,
                "telemetry_quality_reason": stored.get("telemetry_quality_reason") or (
                    f"telemetry older than {ttl:g}s" if quality == QUALITY_STALE and time_stale else ""
                ),
                "stale": quality == QUALITY_STALE,
                "age_s": round(float(age_s), 3) if isinstance(age_s, (int, float)) and not isinstance(age_s, bool) else None,
                "allocatable_basis": basis,
                "allocatable_basis_source": stored.get("allocatable_basis_source") or stored.get("memory_basis_source") or "",
                "scheduling_capacity_mib": capacity,
                "memory_basis_mib": capacity,
                "memory_basis_source": stored.get("memory_basis_source") or stored.get("allocatable_basis_source") or "",
                "reserve_mib": _nonneg(stored.get("reserve_mib")),
                "rss_source": stored.get("rss_source") or "",
                "native_allocations_source": stored.get("native_allocations_source") or "",
                "backend_cache_source": stored.get("backend_cache_source") or "",
                "physical_memory_source": stored.get("physical_memory_source") or "",
                "system_available_memory_source": stored.get("system_available_memory_source") or "",
                "physical_memory_mib": _nonneg(stored.get("physical_memory")),
                "system_available_memory_mib": _nonneg(stored.get("system_available_memory")),
                "worker_rss_mib": _nonneg(stored.get("worker_rss")),
                "worker_native_allocations_mib": _nonneg(stored.get("worker_native_allocations")),
                "worker_backend_cache_mib": _nonneg(stored.get("worker_backend_cache")),
                "allocatable_memory_mib": allocatable,
                "allocatable_includes_worker_overhead": bool(
                    stored.get("allocatable_includes_worker_overhead", False)
                    or stored_basis_source in POST_OVERHEAD_ALLOCATABLE_SOURCES
                ),
            }
            return out
    chain = _container_chain(row)
    physical, physical_source, _ = _first_from_chain(chain, _PHYSICAL_KEYS)
    available, available_source, _ = _first_from_chain(chain, _AVAILABLE_KEYS)
    alloc_explicit, alloc_source, _ = _first_from_chain(chain, _ALLOC_KEYS)
    alloc_source_hint: str | None = None
    container_includes_overhead = False
    for _label, _container in chain:
        if _container.get("allocatable_includes_worker_overhead") is True:
            container_includes_overhead = True
        if alloc_source_hint is None:
            for _key in ("allocatable_mib_source", "allocatable_source", "memory_basis_source"):
                _raw_source = _container.get(_key)
                if _raw_source is not None and str(_raw_source).strip():
                    alloc_source_hint = str(_raw_source).strip()
                    break
    rss, rss_source, _ = _first_from_chain(chain, _RSS_KEYS)
    native, native_source, _ = _first_from_chain(chain, _NATIVE_KEYS)
    cache, cache_source, _ = _first_from_chain(chain, _CACHE_KEYS)
    reserve, reserve_source, _ = _first_from_chain(chain, _RESERVE_KEYS)
    explicit_quality, stale_flag, fresh_flag = _explicit_quality(row)
    observed_epoch_value, observed_field = _observed_epoch(row)
    observed_field = observed_field or (
        (alloc_source or available_source) and f"{alloc_source or available_source}.value"
    )
    age_s: float | None = None
    time_stale = False
    if observed_epoch_value is not None:
        age_s = max(0.0, current - observed_epoch_value)
        if observed_epoch_value > current + MAX_FUTURE_SKEW_S:
            time_stale = True
        elif age_s > ttl:
            time_stale = True

    basis = "none"
    allocatable: float | None = None
    basis_source = ""
    if alloc_explicit is not None:
        allocatable = float(alloc_explicit)
        basis = "explicit_alloc"
        basis_source = str(alloc_source_hint or alloc_source or "row.allocatable_mib")
        quality = explicit_quality or QUALITY_MEASURED
    elif available is not None and available > 0:
        allocatable = float(available)
        basis = "raw_available"
        basis_source = available_source or "row.free_mib"
        quality = explicit_quality or QUALITY_ESTIMATED
    else:
        quality = explicit_quality or QUALITY_UNAVAILABLE

    # Explicit quality may downgrade but never upgrade stale/missing values.
    if quality in {QUALITY_STALE, QUALITY_UNAVAILABLE}:
        pass
    elif stale_flag is True or time_stale or fresh_flag is False:
        quality = QUALITY_STALE
    elif allocatable is None:
        quality = QUALITY_UNAVAILABLE
    elif explicit_quality in {QUALITY_MEASURED, QUALITY_ESTIMATED}:
        quality = explicit_quality
    elif basis == "raw_available":
        quality = QUALITY_ESTIMATED
    else:
        quality = QUALITY_MEASURED

    reason = ""
    if quality == QUALITY_STALE:
        if stale_flag is True:
            reason = "telemetry source marked stale"
        elif fresh_flag is False:
            reason = "telemetry source marked not fresh"
        elif time_stale:
            reason = f"telemetry older than {ttl:g}s"
        else:
            reason = "telemetry stale"
    elif quality == QUALITY_UNAVAILABLE:
        if allocatable is None:
            reason = "allocatable mobile memory telemetry unavailable"
        else:
            reason = "telemetry marked unavailable"

    # Scheduling capacity is zero unless fresh measured/estimated values exist.
    capacity = (
        float(allocatable)
        if quality in {QUALITY_MEASURED, QUALITY_ESTIMATED} and allocatable is not None and allocatable > 0
        else 0.0
    )
    observed_iso = _iso(observed_epoch_value)
    return {
        "physical_memory": physical,
        "system_available_memory": available,
        "worker_rss": rss,
        "worker_native_allocations": native,
        "worker_backend_cache": cache,
        "allocatable_memory": allocatable,
        "observed_at": observed_iso,
        "observed_at_epoch": observed_epoch_value,
        "observed_at_source": observed_field,
        "telemetry_quality": quality,
        "telemetry_quality_reason": reason,
        "stale": quality == QUALITY_STALE,
        "age_s": round(age_s, 3) if age_s is not None else None,
        "allocatable_basis": basis,
        "allocatable_basis_source": basis_source,
        "scheduling_capacity_mib": capacity,
        "memory_basis_mib": capacity,
        "memory_basis_source": basis_source if allocatable is not None else "",
        "reserve_mib": reserve,
        "reserve_source": reserve_source or "",
        "rss_source": rss_source or "",
        "native_allocations_source": native_source or "",
        "backend_cache_source": cache_source or "",
        "physical_memory_source": physical_source or "",
        "system_available_memory_source": available_source or "",
        # Flat MiB aliases for server/API rows and simpler callers.
        "physical_memory_mib": physical,
        "system_available_memory_mib": available,
        "worker_rss_mib": rss,
        "worker_native_allocations_mib": native,
        "worker_backend_cache_mib": cache,
        "allocatable_memory_mib": allocatable,
        "allocatable_includes_worker_overhead": bool(
            container_includes_overhead
            or basis_source in POST_OVERHEAD_ALLOCATABLE_SOURCES
        ),
    }


def contract_flat_fields(contract: Mapping[str, Any] | None) -> dict[str, Any]:
    """Public flattened contract fields for API/state rows."""
    if not isinstance(contract, Mapping):
        return {}
    keys = (
        "physical_memory",
        "system_available_memory",
        "worker_rss",
        "worker_native_allocations",
        "worker_backend_cache",
        "allocatable_memory",
        "observed_at",
        "telemetry_quality",
        "telemetry_quality_reason",
        "allocatable_basis",
        "allocatable_basis_source",
        "allocatable_includes_worker_overhead",
        "age_s",
        "reserve_mib",
    )
    return {key: contract.get(key) for key in keys}


__all__ = [
    "DEFAULT_TELEMETRY_TTL_S",
    "POST_OVERHEAD_ALLOCATABLE_SOURCES",
    "QUALITY_ESTIMATED",
    "QUALITY_MEASURED",
    "QUALITY_STALE",
    "QUALITY_UNAVAILABLE",
    "VALID_QUALITIES",
    "contract_flat_fields",
    "memory_contract",
    "telemetry_ttl_s",
]
