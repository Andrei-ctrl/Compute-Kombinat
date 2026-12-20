#!/usr/bin/env python3
"""Explicit memory accounting for Compute Kombinat cluster capacity.

Distinguishes physical totals, reported free, and allocatable weight budget
after safety / KV / RPC / compute reserves. Unified phone RAM is not summed
twice across backends on the same host.

Deployable capacity counts only online RPC workers; endpoints marked offline
or HANDSHAKE_FAILED are excluded.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

import membership_policy as _device_policy
import mobile_rpc_policy
from layer_split import (
    COMPUTE_BUFFER_MIB,
    RPC_OVERHEAD_MIB,
    BackendBudget,
    build_budgets,
    classify,
    device_uid,
    safety_margin_mib,
    usable_mib,
)

HANDSHAKE_FAILED = "HANDSHAKE_FAILED"
OFFLINE_REASON = "RPC worker offline"

ExclusionKind = Literal[
    "offline",
    "handshake_failed",
    "no_usable_memory",
    "shared_pool_exhausted",
    "mobile_candidate",
    "mobile_rpc_disabled_worker_overhead",
    "",
]

# RPC pools backed by host system RAM. GPU/VRAM pools and unified mobile pools
# must never be capped by a host-memory sample.
CPU_HOST_POOL_KINDS = frozenset({"server-cpu", "pc-cpu", "cpu", "extra-cpu"})
MOBILE_UNIFIED_KINDS = frozenset({"phone", "unified"})
MOBILE_CANDIDATE_REASON = "Mobile candidate telemetry; not an RPC deployable worker"

# Mobile ggml-rpc backends often advertise the full Vulkan/Metal/CPU heap as
# both total and free. PrivateLM's UI uses OS available RAM (Android
# MemAvailable / ActivityManager, iOS os_proc_available ∩ Metal working set),
# which is substantially lower. When free≈total, estimate that usable pool.
_MOBILE_FREE_INFLATED_RATIO = 0.90
# Android: OS + services typically keep ~2.8–3.2 GiB off the table even when
# "idle". Empirically matches PrivateLM MemAvailable on S10 (~4.4 of 7.3) and
# S23 (~4.0 of 6.9).
ANDROID_SYSTEM_RESERVE_MIB = 3000
# iOS: Metal heap free≈total; PrivateLM usableMemoryMb ≈ ~72% of that heap
# (min of process available and recommendedMaxWorkingSetSize).
IOS_USABLE_HEAP_FRACTION = 0.725


def _host_of(endpoint: str) -> str:
    return endpoint.rsplit(":", 1)[0] if endpoint else ""


def _is_ios(os_name: str | None) -> bool:
    kind = (os_name or "").lower()
    return kind in {"ios", "iphone", "ipad", "ipados"} or "ios" in kind


def _is_android(os_name: str | None) -> bool:
    kind = (os_name or "").lower()
    return kind == "android" or "android" in kind


def mobile_free_looks_inflated(total_mib: int, free_mib: int) -> bool:
    """True when RPC free is essentially the whole heap (not OS MemAvailable)."""
    if total_mib <= 0 or free_mib <= 0:
        return False
    return free_mib >= int(total_mib * _MOBILE_FREE_INFLATED_RATIO)


def estimate_mobile_available_mib(
    total_mib: int,
    free_mib: int,
    os_name: str | None = None,
) -> int:
    """Map RPC-reported mobile heap memory to PrivateLM-style available MiB.

    Trusts free_mib when it already looks like real headroom. Otherwise
    estimates from total using platform heuristics aligned with the app UI.
    """
    total = max(0, int(total_mib))
    free = max(0, int(free_mib))
    if total <= 0:
        return free
    if not mobile_free_looks_inflated(total, free):
        return free

    if _is_ios(os_name):
        estimated = int(total * IOS_USABLE_HEAP_FRACTION)
    elif _is_android(os_name) or not os_name:
        # Default mobile path is Android-like unified RAM when OS unknown.
        estimated = max(0, total - ANDROID_SYSTEM_RESERVE_MIB)
        low = int(total * 0.45)
        high = int(total * 0.70)
        estimated = min(high, max(low, estimated))
    else:
        estimated = int(total * 0.60)

    # Never invent more free than RPC claimed, and never exceed total.
    return max(0, min(free, total, estimated))


def correct_mobile_device_memory(
    devices: list[dict],
    *,
    phone_hosts: set[str] | None = None,
    endpoint_os: dict[str, str] | None = None,
) -> list[dict]:
    """Rewrite free_mib on mobile RPC rows when the heap is advertised as free.

    Preserves original free as free_mib_raw. Non-mobile endpoints unchanged.
    """
    hosts = {h for h in (phone_hosts or set()) if h}
    os_by_ep = dict(endpoint_os or {})
    out: list[dict] = []
    for dev in devices:
        row = dict(dev)
        endpoint = str(row.get("endpoint") or "")
        host = _host_of(endpoint)
        os_name = os_by_ep.get(endpoint) or os_by_ep.get(host) or ""
        is_phone = bool(hosts and host in hosts) or _is_ios(os_name) or _is_android(os_name)
        if not is_phone:
            row.setdefault("memory_source", "rpc_free")
            out.append(row)
            continue
        total = int(row.get("total_mib") or 0)
        free = int(row.get("free_mib") or 0)
        corrected = estimate_mobile_available_mib(total, free, os_name or None)
        if corrected != free:
            row["free_mib_raw"] = free
            row["free_mib"] = corrected
            row["memory_source"] = "estimated_available"
        else:
            row["memory_source"] = "rpc_free"
        out.append(row)
    return out


def endpoint_handshake_failed(dev: dict, handshake_failed: set[str] | None = None) -> bool:
    """True when RPC probing reported a bad handshake for this endpoint."""
    endpoint = str(dev.get("endpoint") or "")
    if handshake_failed and endpoint in handshake_failed:
        return True
    status = str(dev.get("rpc_status") or dev.get("rpc_probe") or dev.get("status") or "")
    upper = status.upper()
    return upper == HANDSHAKE_FAILED or "HANDSHAKE_FAILED" in upper


def endpoint_worker_online(
    dev: dict,
    online_endpoints: set[str] | None,
) -> bool:
    if dev.get("online") is False or dev.get("worker") == "down":
        return False
    if online_endpoints is None:
        return True
    endpoint = str(dev.get("endpoint") or "")
    host = _host_of(endpoint)
    online_hosts = {_host_of(e) for e in online_endpoints}
    return endpoint in online_endpoints or (bool(host) and host in online_hosts)


def infer_handshake_failed_endpoints(
    configured_endpoints: list[str] | set[str],
    rpc_devices: list[dict],
    *,
    online_endpoints: set[str] | None,
) -> set[str]:
    """Configured workers that are 'up' but missing from a successful --list-devices."""
    seen = {str(d.get("endpoint") or "") for d in rpc_devices if d.get("endpoint")}
    failed: set[str] = set()
    for endpoint in configured_endpoints:
        ep = endpoint.strip()
        if not ep or ep in seen:
            continue
        if not endpoint_worker_online({"endpoint": ep}, online_endpoints):
            continue
        failed.add(ep)
    return failed


def _exclusion_kind(reason: str) -> ExclusionKind:
    if not reason:
        return ""
    if HANDSHAKE_FAILED in reason.upper():
        return "handshake_failed"
    if reason == OFFLINE_REASON:
        return "offline"
    if reason == MOBILE_CANDIDATE_REASON:
        return "mobile_candidate"
    if reason == mobile_rpc_policy.MOBILE_RPC_DISABLED_REASON:
        return mobile_rpc_policy.MOBILE_RPC_DISABLED_CODE  # type: ignore[return-value]
    lowered = reason.lower()
    if "stale telemetry" in lowered:
        return mobile_rpc_policy.MOBILE_STALE_TELEMETRY_CODE  # type: ignore[return-value]
    if "unavailable telemetry" in lowered:
        return mobile_rpc_policy.MOBILE_TELEMETRY_UNAVAILABLE_CODE  # type: ignore[return-value]
    if "insufficient allocatable memory" in lowered:
        return mobile_rpc_policy.MOBILE_INSUFFICIENT_MEMORY_CODE  # type: ignore[return-value]
    if "mobile_worker_drained" in lowered or "mobile worker drained" in lowered:
        return "mobile_worker_drained"  # type: ignore[return-value]
    if "usable memory" in lowered:
        return "no_usable_memory"
    if "shared" in lowered:
        return "shared_pool_exhausted"
    return ""


def _as_number(value: Any) -> int | float | None:
    """Return a finite non-negative number, or None for invalid input."""
    if isinstance(value, bool) or value is None:
        return None
    if not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or number < 0:
        return None
    if isinstance(value, int):
        return value
    return int(number) if number.is_integer() else number


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on", "stale"}
    return bool(value)


def _clean_mib(value: float, *, original: int | float | None = None) -> int | float:
    if original is not None and isinstance(original, int) and math.isclose(value, original, abs_tol=1e-9):
        return original
    if math.isclose(value, round(value), abs_tol=1e-9):
        return int(round(value))
    return round(float(value), 6)


def normalize_host_memory_sample(
    value: Mapping[str, Any] | int | float | None,
    *,
    default_reserve_mib: float = 0.0,
) -> dict[str, Any]:
    """Normalize one host memory sample into a pure, JSON-friendly mapping.

    Accepts either a bare available-MiB number or a mapping with optional
    available_mib, total_mib, reserve_mib, source, observed_at and stale.
    Invalid/negative/non-finite numbers are treated as unknown. Missing
    reserve_mib falls back to ``default_reserve_mib``.
    """
    default_reserve = _as_number(default_reserve_mib)
    if default_reserve is None:
        default_reserve = 0
    if isinstance(value, Mapping):
        present = True
        def pick(*keys: str) -> Any:
            for key in keys:
                if key in value and value.get(key) is not None:
                    return value.get(key)
            return None
        available = _as_number(
            pick(
                "available_mib",
                "memory_available_mib",
                "available_ram_mib",
                "ram_available_mib",
            )
        )
        total = _as_number(
            pick("total_mib", "memory_total_mib", "total_ram_mib", "ram_total_mib")
        )
        reserve_raw = pick("reserve_mib", "memory_reserve_mib", "reserve_ram_mib")
        reserve = _as_number(reserve_raw)
        if reserve is None:
            reserve = default_reserve
        stale = _as_bool(value.get("stale")) if "stale" in value else False
        source_raw = value.get("source")
        source = str(source_raw).strip() if source_raw not in (None, "") else None
        observed_at = value.get("observed_at")
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        available = _as_number(value)
        present = available is not None
        total = None
        reserve = default_reserve
        stale = False
        source = None
        observed_at = None
    else:
        available = None
        present = False
        total = None
        reserve = default_reserve
        stale = False
        source = None
        observed_at = None
    fresh = bool(present and not stale and available is not None)
    return {
        "available_mib": available,
        "total_mib": total,
        "reserve_mib": reserve,
        "source": source,
        "observed_at": observed_at,
        "stale": bool(stale),
        "fresh": fresh,
        "present": bool(present),
    }


def normalize_host_memory_samples(
    host_memory: Mapping[str, Any] | None,
    *,
    default_reserve_mib: float = 0.0,
) -> dict[str, dict[str, Any]]:
    """Normalize a host_memory mapping keyed by host, endpoint or device id."""
    samples: dict[str, dict[str, Any]] = {}
    if not isinstance(host_memory, Mapping):
        return samples
    for raw_key, raw_sample in host_memory.items():
        key = str(raw_key or "").strip()
        if not key:
            continue
        samples[key] = normalize_host_memory_sample(
            raw_sample,
            default_reserve_mib=default_reserve_mib,
        )
    return samples


def resolve_device_host(
    dev: Mapping[str, Any],
    endpoint_hosts: Mapping[str, str] | None = None,
) -> str:
    """Resolve the physical host for a device row.

    ``endpoint_hosts`` may map a full endpoint, device id or raw host to a
    physical host id.
    """
    endpoint = str(dev.get("endpoint") or "")
    raw_host = _host_of(endpoint)
    dev_id = str(dev.get("id") or dev.get("device_id") or "")
    if isinstance(endpoint_hosts, Mapping):
        for key in (endpoint, dev_id, raw_host):
            if key and key in endpoint_hosts and str(endpoint_hosts.get(key) or "").strip():
                return str(endpoint_hosts[key]).strip()
    for key in ("physical_host", "host"):
        value = str(dev.get(key) or "").strip()
        if value:
            return value
    return raw_host


def is_mobile_device(
    dev: Mapping[str, Any],
    *,
    phone_hosts: set[str] | None = None,
    endpoint_hosts: Mapping[str, str] | None = None,
) -> bool:
    """True for phone/unified-memory candidate rows (never RPC deployable)."""
    if _as_bool(dev.get("mobile")) or _as_bool(dev.get("is_phone")) or _as_bool(dev.get("phone")):
        return True
    kind = str(dev.get("kind") or "").strip().lower()
    if kind in MOBILE_UNIFIED_KINDS:
        return True
    endpoint = str(dev.get("endpoint") or "")
    raw_host = _host_of(endpoint)
    resolved_host = resolve_device_host(dev, endpoint_hosts)
    phones = {str(host) for host in (phone_hosts or set()) if host}
    if raw_host in phones or (resolved_host and resolved_host in phones):
        return True
    os_name = str(dev.get("os") or dev.get("platform") or "")
    if os_name and (_is_ios(os_name) or _is_android(os_name)):
        return True
    return False


def _qualified_mobile_device(
    row: Mapping[str, Any],
    *,
    phone_hosts: set[str] | None = None,
) -> bool:
    """True only for mobile rows with explicit qualification+protocol evidence."""
    if not is_mobile_device(row, phone_hosts=phone_hosts):
        return False
    assessment = _device_policy.device_rpc_qualification(
        row,
        phone_hosts=phone_hosts,
        strict_phone_qualification=True,
    )
    return bool(assessment.get("qualified") and assessment.get("rpc_compatible") is not False)


def partition_mobile_devices(
    devices: list[dict],
    *,
    phone_hosts: set[str] | None = None,
    endpoint_hosts: Mapping[str, str] | None = None,
    mobile_rpc_enabled: bool | None = None,
) -> tuple[list[dict], list[dict]]:
    """Split rows into (RPC capacity rows, mobile candidate telemetry rows).

    Candidate/unqualified phones always stay telemetry-only.  Only a phone
    carrying explicit RPC-qualified + compatible evidence may enter capacity,
    and only while the mobile RPC placement gate is explicitly enabled.
    """
    enabled = (
        mobile_rpc_policy.mobile_rpc_enabled()
        if mobile_rpc_enabled is None
        else bool(mobile_rpc_enabled)
    )
    rpc_rows: list[dict] = []
    mobile_rows: list[dict] = []
    for dev in devices:
        row = dict(dev)
        if is_mobile_device(row, phone_hosts=phone_hosts, endpoint_hosts=endpoint_hosts):
            if enabled and _qualified_mobile_device(row, phone_hosts=phone_hosts):
                rpc_rows.append(row)
            else:
                mobile_rows.append(row)
        else:
            rpc_rows.append(row)
    return rpc_rows, mobile_rows


def _infer_device_kind(
    dev: Mapping[str, Any],
    *,
    mobile: bool,
    phone_hosts: set[str] | None = None,
) -> str:
    kind = str(dev.get("kind") or "").strip().lower()
    if kind in MOBILE_UNIFIED_KINDS:
        return kind
    if mobile:
        return "phone"
    if kind:
        return kind
    total = _as_number(dev.get("total_mib")) or 0
    endpoint = str(dev.get("endpoint") or "")
    try:
        inferred, _ = classify(endpoint, int(total), 0, phone_hosts)
        return inferred
    except Exception:  # noqa: BLE001 - classification fallback only
        return "cpu"


def _host_memory_candidates(
    dev: Mapping[str, Any],
    host: str,
    endpoint_hosts: Mapping[str, str] | None,
) -> list[str]:
    endpoint = str(dev.get("endpoint") or "")
    raw_host = _host_of(endpoint)
    candidates: list[str] = []
    for value in (
        endpoint,
        dev.get("id"),
        dev.get("device_id"),
        host,
        raw_host,
        dev.get("physical_host"),
        dev.get("host"),
    ):
        text = str(value or "").strip()
        if text and text not in candidates:
            candidates.append(text)
    if isinstance(endpoint_hosts, Mapping):
        mapped = endpoint_hosts.get(endpoint)
        if mapped:
            text = str(mapped).strip()
            if text and text not in candidates:
                candidates.append(text)
    return candidates


def _distribute_cap(pool_frees: list[float], cap_limit: float) -> list[float]:
    total = sum(pool_frees)
    if total <= 0 or cap_limit <= 0:
        return [0.0 for _ in pool_frees]
    if cap_limit >= total:
        return list(pool_frees)
    allocations = [
        min(free, free * cap_limit / total) if free > 0 else 0.0
        for free in pool_frees
    ]
    over = sum(allocations) - cap_limit
    if over > 0:
        largest = max(range(len(allocations)), key=lambda index: allocations[index])
        allocations[largest] = max(0.0, allocations[largest] - over)
    return allocations


def apply_host_memory_caps(
    devices: list[dict],
    host_memory: Mapping[str, Mapping[str, Any] | int | float] | None,
    *,
    endpoint_hosts: Mapping[str, str] | None = None,
    default_reserve_mib: float = 0.0,
    phone_hosts: set[str] | None = None,
) -> tuple[list[dict], dict[str, Any]]:
    """Cap host-RAM RPC pools using OS/agent memory samples.

    For each physical host, only CPU/host-RAM pools (server-cpu, pc-cpu, cpu,
    extra-cpu) are capped so their combined ``free_mib`` does not exceed
    ``max(0, available_mib - reserve_mib)``. Multiple CPU pools on one host
    share the cap proportionally to their reported ``free_mib``. GPU/VRAM and
    mobile unified pools are never capped by system RAM. ``total_mib`` is
    never rewritten and input rows are never mutated.

    Stale or missing samples leave numeric values unchanged and attach
    ``memory_cap`` metadata with ``applied=False`` and freshness evidence.
    Returns ``(rows, metadata)`` where metadata has normalized ``samples``,
    per-``hosts`` cap evidence and per-``endpoints`` cap metadata.
    """
    normalized = normalize_host_memory_samples(
        host_memory,
        default_reserve_mib=default_reserve_mib,
    )
    exact_lookup = dict(normalized)
    casefold_lookup: dict[str, dict[str, Any]] = {}
    for key, sample in normalized.items():
        casefold_lookup.setdefault(key.casefold(), sample)

    default_reserve = _as_number(default_reserve_mib)
    if default_reserve is None:
        default_reserve = 0
    out: list[dict] = [dict(dev) for dev in devices]
    metadata: dict[str, Any] = {
        "samples": {key: dict(sample) for key, sample in normalized.items()},
        "hosts": {},
        "endpoints": {},
    }
    groups: dict[str, list[int]] = {}
    keys_by_index: dict[int, list[str]] = {}

    for index, row in enumerate(out):
        endpoint = str(row.get("endpoint") or "")
        host = resolve_device_host(row, endpoint_hosts)
        mobile = is_mobile_device(
            row,
            phone_hosts=phone_hosts,
            endpoint_hosts=endpoint_hosts,
        )
        kind = _infer_device_kind(row, mobile=mobile, phone_hosts=phone_hosts)
        if mobile or kind not in CPU_HOST_POOL_KINDS:
            continue
        host_key = host or _host_of(endpoint)
        groups.setdefault(host_key, []).append(index)
        keys_by_index[index] = _host_memory_candidates(row, host_key, endpoint_hosts)

    def find_sample(indices: list[int]) -> dict[str, Any] | None:
        candidates: list[str] = []
        for index in indices:
            for candidate in keys_by_index.get(index, []):
                if candidate not in candidates:
                    candidates.append(candidate)
        for candidate in candidates:
            if candidate in exact_lookup:
                return exact_lookup[candidate]
        for candidate in candidates:
            hit = casefold_lookup.get(candidate.casefold())
            if hit is not None:
                return hit
        return None

    for host_key, indices in groups.items():
        sample = find_sample(indices)
        sample_present = sample is not None
        if sample is None:
            sample_info: dict[str, Any] = {
                "available_mib": None,
                "total_mib": None,
                "reserve_mib": default_reserve,
                "source": None,
                "observed_at": None,
                "stale": False,
                "fresh": False,
                "present": False,
            }
        else:
            sample_info = sample
        available = sample_info.get("available_mib")
        reserve = sample_info.get("reserve_mib")
        if reserve is None:
            reserve = default_reserve
        stale = bool(sample_info.get("stale"))
        fresh = bool(sample_info.get("fresh"))
        reported_values: list[int | float] = []
        weight_values: list[float] = []
        for index in indices:
            raw_free = _as_number(out[index].get("free_mib"))
            reported = raw_free if raw_free is not None else 0
            reported_values.append(reported)
            weight_values.append(max(0.0, float(reported)))

        cap_limit: int | float | None = None
        if fresh and available is not None:
            cap_limit = _clean_mib(max(0.0, float(available) - float(reserve)))
            applied = True
            reason = "applied"
            allocations = _distribute_cap(weight_values, float(cap_limit))
        else:
            applied = False
            if not sample_present:
                reason = "missing_sample"
            elif stale:
                reason = "stale"
            else:
                reason = "missing_available"
            allocations = list(weight_values)

        capped_values: list[int | float] = []
        any_changed = False
        for position, index in enumerate(indices):
            row = out[index]
            reported = reported_values[position]
            capped = _clean_mib(allocations[position], original=reported)
            if capped > reported:
                capped = reported
            changed = bool(applied and capped < reported - 1e-9)
            if changed:
                any_changed = True
            capped_values.append(capped)
            cap_meta = {
                "applied": applied,
                "fresh": fresh,
                "changed": changed,
                "reason": reason,
                "host": host_key,
                "reported_free_mib": reported,
                "capped_free_mib": capped,
                "host_available_mib": available,
                "reserve_mib": reserve,
                "source": sample_info.get("source"),
                "observed_at": sample_info.get("observed_at"),
            }
            row["memory_cap"] = dict(cap_meta)
            if changed:
                if "free_mib_raw" not in row:
                    row["free_mib_raw"] = reported
                row["free_mib"] = capped
                row["memory_source"] = "os_memory_cap"
            uid = device_uid(row)
            metadata["endpoints"][uid] = {
                "endpoint": str(row.get("endpoint") or ""),
                **dict(cap_meta),
            }

        host_entry = {
            "host": host_key,
            "endpoints": [
                device_uid(out[index]) for index in indices
            ],
            "reported_free_mib": sum(reported_values),
            "capped_free_mib": sum(capped_values),
            "host_available_mib": available,
            "reserve_mib": reserve,
            "cap_limit_mib": cap_limit,
            "source": sample_info.get("source"),
            "observed_at": sample_info.get("observed_at"),
            "present": sample_present,
            "stale": stale,
            "fresh": fresh,
            "applied": applied,
            "changed": any_changed,
            "reason": reason,
        }
        metadata["hosts"][host_key] = host_entry

    return out, metadata


@dataclass(frozen=True)
class ModelWeightMemoryPartition:
    """Split model weights into coordinator CPU_Mapped vs per-RPC budgets.

    llama.cpp keeps token embeddings (``token_embd.weight``) in coordinator
    ``CPU_Mapped`` memory instead of charging them to the first RPC device.
    """

    total_mib: float
    coordinator_mapped_mib: float
    prediction_mib: float
    rpc_layer_mib: float
    rpc_output_mib: float
    rpc_norm_other_mib: float
    rpc_total_mib: float
    n_layers: int = 0

    @property
    def rpc_non_layer_mib(self) -> float:
        return self.rpc_output_mib + self.rpc_norm_other_mib

    def as_dict(self) -> dict[str, Any]:
        return {
            "total_mib": round(self.total_mib, 6),
            "coordinator_mapped_mib": round(self.coordinator_mapped_mib, 6),
            "prediction_mib": round(self.prediction_mib, 6),
            "rpc_weight_mib": round(self.rpc_total_mib, 6),
            "rpc_layer_mib": round(self.rpc_layer_mib, 6),
            "rpc_output_mib": round(self.rpc_output_mib, 6),
            "rpc_norm_other_mib": round(self.rpc_norm_other_mib, 6),
            "rpc_non_layer_mib": round(self.rpc_non_layer_mib, 6),
            "n_layers": self.n_layers,
        }


def split_model_weight_memory(model: Any) -> ModelWeightMemoryPartition:
    """Build a coordinator/RPC weight partition from a GGUF/size table or mapping.

    Accepts ``GGUFInfo`` (uses its ``size_table``), ``ModelSizeTable`` or any
    object with ``layer_bytes`` and ``embedding_bytes`` attributes, or a
    mapping with ``layer_bytes``/``layer_sizes_mib`` plus non-layer byte keys.
    """
    source = model
    if hasattr(source, "size_table"):
        table = getattr(source, "size_table")
        if table is not None:
            source = table
    if isinstance(source, Mapping):
        raw_layers = source.get("layer_bytes")
        if raw_layers is not None:
            layer_bytes = [int(value) for value in raw_layers]
        else:
            raw_mib = source.get("layer_sizes_mib")
            if raw_mib is not None:
                layer_bytes = [int(round(float(value) * 1024 * 1024)) for value in raw_mib]
            else:
                layer_bytes = []
        embed_bytes = int(source.get("embedding_bytes", 0) or 0)
        output_bytes = int(source.get("output_bytes", 0) or 0)
        norm_bytes = int(source.get("norm_bytes", 0) or 0)
        other_bytes = int(source.get("other_bytes", 0) or 0)
        prediction_bytes = int(source.get("prediction_bytes", 0) or 0)
    else:
        raw_layers = getattr(source, "layer_bytes", ()) or ()
        layer_bytes = [int(value) for value in raw_layers]
        embed_bytes = int(getattr(source, "embedding_bytes", 0) or 0)
        output_bytes = int(getattr(source, "output_bytes", 0) or 0)
        norm_bytes = int(getattr(source, "norm_bytes", 0) or 0)
        other_bytes = int(getattr(source, "other_bytes", 0) or 0)
        prediction_bytes = int(getattr(source, "prediction_bytes", 0) or 0)
    for label, values in (
        ("layer_bytes", layer_bytes),
        ("embedding_bytes", [embed_bytes]),
        ("output_bytes", [output_bytes]),
        ("norm_bytes", [norm_bytes]),
        ("other_bytes", [other_bytes]),
        ("prediction_bytes", [prediction_bytes]),
    ):
        if any(int(value) < 0 for value in values):
            raise ValueError(f"{label} must be non-negative")
    scale = 1.0 / (1024.0 * 1024.0)
    layer_total = sum(layer_bytes)
    total = (
        layer_total
        + embed_bytes
        + output_bytes
        + norm_bytes
        + other_bytes
        + prediction_bytes
    )
    return ModelWeightMemoryPartition(
        total_mib=total * scale,
        coordinator_mapped_mib=embed_bytes * scale,
        prediction_mib=prediction_bytes * scale,
        rpc_layer_mib=layer_total * scale,
        rpc_output_mib=output_bytes * scale,
        rpc_norm_other_mib=(norm_bytes + other_bytes) * scale,
        rpc_total_mib=(total - embed_bytes - prediction_bytes) * scale,
        n_layers=len(layer_bytes),
    )


@dataclass
class CoordinatorMemoryAccount:
    """Coordinator-local memory requirement (CPU_Mapped embedding + reserves).

    Embedding weights are not charged to RPC device budgets; they live in the
    coordinator process's CPU-mapped memory alongside OS/worker reserve and
    compute/output buffers.
    """

    mapped_model_mib: float
    os_reserve_mib: float
    compute_output_buffers_mib: float
    available_mib: float | None = None
    total_mib: float | None = None
    source: str = ""
    draft_model_mib: float = 0.0

    @property
    def reserves_total_mib(self) -> float:
        return float(self.os_reserve_mib) + float(self.compute_output_buffers_mib)

    @property
    def required_mib(self) -> float:
        return (
            float(self.mapped_model_mib)
            + float(self.draft_model_mib)
            + self.reserves_total_mib
        )

    @property
    def capacity_checked(self) -> bool:
        return self.available_mib is not None

    @property
    def fits(self) -> bool | None:
        if self.available_mib is None:
            return None
        return self.required_mib <= float(self.available_mib) + 1e-6

    @property
    def deficit_mib(self) -> float:
        if self.available_mib is None:
            return 0.0
        return max(0.0, self.required_mib - float(self.available_mib))

    def as_dict(self) -> dict[str, Any]:
        return {
            "mapped_model_mib": round(float(self.mapped_model_mib), 3),
            "coordinator_mapped_mib": round(float(self.mapped_model_mib), 3),
            "draft_model_mib": round(float(self.draft_model_mib), 3),
            "os_reserve_mib": round(float(self.os_reserve_mib), 3),
            "compute_output_buffers_mib": round(
                float(self.compute_output_buffers_mib), 3
            ),
            "reserves_total_mib": round(self.reserves_total_mib, 3),
            "required_mib": round(self.required_mib, 3),
            "available_mib": (
                round(float(self.available_mib), 3)
                if self.available_mib is not None
                else None
            ),
            "total_mib": (
                round(float(self.total_mib), 3)
                if self.total_mib is not None
                else None
            ),
            "capacity_checked": self.capacity_checked,
            "fits": self.fits,
            "deficit_mib": round(self.deficit_mib, 3),
            "source": self.source,
        }


def _nonneg_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{label} must be finite and >= 0")
    return number


def coordinator_memory_requirement(
    mapped_model_mib: float,
    *,
    available_mib: float | None = None,
    os_reserve_mib: float | None = None,
    reserve_mib: float | None = None,
    compute_output_buffers_mib: float | None = None,
    compute_buffers_mib: float | None = None,
    output_buffers_mib: float | None = None,
    total_mib: float | None = None,
    kind: str = "pc-cpu",
    source: str = "",
    draft_model_mib: float = 0.0,
) -> CoordinatorMemoryAccount:
    """Account coordinator CPU_Mapped weights + OS/worker + compute/output reserves.

    ``reserve_mib`` is an alias for the coordinator OS/worker reserve.  The
    compute/output buffer reserve defaults to the same ``COMPUTE_BUFFER_MIB``
    used for RPC workers; pass ``compute_output_buffers_mib`` to override the
    combined value or supply measured ``compute_buffers_mib`` /
    ``output_buffers_mib`` components (they are summed, never double-counted).
    """
    mapped = _nonneg_float(mapped_model_mib, "mapped_model_mib")
    if available_mib is not None:
        available = _nonneg_float(available_mib, "available_mib")
    else:
        available = None
    if total_mib is not None:
        total = _nonneg_float(total_mib, "total_mib")
    else:
        total = None
    if os_reserve_mib is not None:
        os_reserve = _nonneg_float(os_reserve_mib, "os_reserve_mib")
        if reserve_mib is not None:
            _ = _nonneg_float(reserve_mib, "reserve_mib")
    elif reserve_mib is not None:
        os_reserve = _nonneg_float(reserve_mib, "reserve_mib")
    else:
        os_reserve = float(safety_margin_mib(kind))
    if compute_output_buffers_mib is not None:
        compute_output = _nonneg_float(
            compute_output_buffers_mib, "compute_output_buffers_mib"
        )
    else:
        compute_part = (
            _nonneg_float(compute_buffers_mib, "compute_buffers_mib")
            if compute_buffers_mib is not None
            else float(COMPUTE_BUFFER_MIB)
        )
        output_part = (
            _nonneg_float(output_buffers_mib, "output_buffers_mib")
            if output_buffers_mib is not None
            else 0.0
        )
        compute_output = compute_part + output_part
    draft = _nonneg_float(draft_model_mib, "draft_model_mib")
    return CoordinatorMemoryAccount(
        mapped_model_mib=mapped,
        os_reserve_mib=os_reserve,
        compute_output_buffers_mib=compute_output,
        available_mib=available,
        total_mib=total,
        source=str(source or ""),
        draft_model_mib=draft,
    )


@dataclass
class ReserveBreakdown:
    safety_reserve_mib: float
    kv_reserve_mib: float
    compute_buffers_mib: float
    rpc_overhead_mib: float
    mobile_worker_overhead_mib: float = 0.0

    @property
    def total_mib(self) -> float:
        return (
            self.safety_reserve_mib
            + self.kv_reserve_mib
            + self.compute_buffers_mib
            + self.rpc_overhead_mib
            + self.mobile_worker_overhead_mib
        )

    @property
    def compute_output_buffers_mib(self) -> float:
        """Alias: the compute reserve covers both compute and output buffers."""
        return self.compute_buffers_mib

    def as_dict(self) -> dict[str, float]:
        return {
            "safety_reserve_mib": round(self.safety_reserve_mib, 2),
            "kv_reserve_mib": round(self.kv_reserve_mib, 2),
            "compute_buffers_mib": round(self.compute_buffers_mib, 2),
            "rpc_overhead_mib": round(self.rpc_overhead_mib, 2),
            "mobile_worker_overhead_mib": round(self.mobile_worker_overhead_mib, 2),
            "reserves_total_mib": round(self.total_mib, 2),
        }


@dataclass
class EndpointMemoryAccount:
    endpoint: str
    kind: str
    deployable: bool
    physical_total_mib: int
    reported_free_mib: int
    allocatable_mib: float
    weight_budget_mib: float
    reserves: ReserveBreakdown
    shared_group: str = ""
    excluded_reason: str = ""
    exclusion: ExclusionKind = ""
    memory_source: str = ""
    memory_observed_at: Any = None
    memory_fresh: bool | None = None
    memory_cap: dict[str, Any] | None = None
    mobile_candidate: bool = False
    mobile: bool = False
    memory_basis_mib: float | None = None
    memory_basis_source: str = ""
    mobile_worker_overhead_source: str = ""
    telemetry_quality: str = ""
    telemetry_observed_at: str | None = None
    telemetry_quality_reason: str = ""
    physical_memory_mib: float | None = None
    system_available_memory_mib: float | None = None
    worker_rss_mib: float | None = None
    worker_native_allocations_mib: float | None = None
    worker_backend_cache_mib: float | None = None
    allocatable_memory_mib: float | None = None
    allocatable_basis: str = ""
    allocatable_basis_source: str = ""
    peak_worker_overhead_mib: float = 0.0
    overhead_margin_mib: float = 0.0
    mobile_min_reserve_mib: float = 0.0
    overhead_profile_measured: bool = False
    overhead_profile_device_id: str | None = None
    overhead_profile_confidence: float | None = None
    overhead_profile_sample_count: int | None = None
    deficit_mib: float = 0.0
    sustained_qualified: bool = False

    def as_dict(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "endpoint": self.endpoint,
            "kind": self.kind,
            "deployable": self.deployable,
            "physical_total_mib": self.physical_total_mib,
            "reported_free_mib": self.reported_free_mib,
            "allocatable_mib": round(self.allocatable_mib, 2),
            "weight_budget_mib": round(self.weight_budget_mib, 2),
            "shared_group": self.shared_group,
            "excluded_reason": self.excluded_reason,
            "exclusion": self.exclusion,
            "exclusion_code": self.exclusion,
            **self.reserves.as_dict(),
        }
        if self.memory_source:
            row["memory_source"] = self.memory_source
        if self.memory_observed_at is not None:
            row["memory_observed_at"] = self.memory_observed_at
        if self.memory_fresh is not None:
            row["memory_fresh"] = self.memory_fresh
        if self.memory_cap is not None:
            row["memory_cap"] = dict(self.memory_cap)
        if self.mobile_candidate:
            row["mobile_candidate"] = True
        if self.mobile:
            row["mobile"] = True
            row["phone"] = True
        if self.memory_basis_mib is not None:
            row["memory_basis_mib"] = round(float(self.memory_basis_mib), 2)
        if self.memory_basis_source:
            row["memory_basis_source"] = self.memory_basis_source
        if self.mobile_worker_overhead_source:
            row["mobile_worker_overhead_source"] = self.mobile_worker_overhead_source
        if self.peak_worker_overhead_mib:
            row["peak_worker_overhead_mib"] = round(float(self.peak_worker_overhead_mib), 2)
        if self.overhead_margin_mib:
            row["overhead_margin_mib"] = round(float(self.overhead_margin_mib), 2)
        if self.mobile_min_reserve_mib:
            row["mobile_min_reserve_mib"] = round(float(self.mobile_min_reserve_mib), 2)
        if self.deficit_mib:
            row["deficit_mib"] = round(float(self.deficit_mib), 2)
        if self.sustained_qualified:
            row["sustained_qualified"] = True
        if self.telemetry_quality:
            row["telemetry_quality"] = self.telemetry_quality
            row["telemetry_observed_at"] = self.telemetry_observed_at
            if self.telemetry_quality_reason:
                row["telemetry_quality_reason"] = self.telemetry_quality_reason
        for key, value in (
            ("physical_memory_mib", self.physical_memory_mib),
            ("system_available_memory_mib", self.system_available_memory_mib),
            ("worker_rss_mib", self.worker_rss_mib),
            ("worker_native_allocations_mib", self.worker_native_allocations_mib),
            ("worker_backend_cache_mib", self.worker_backend_cache_mib),
            ("allocatable_memory_mib", self.allocatable_memory_mib),
            ("physical_memory", self.physical_memory_mib),
            ("system_available_memory", self.system_available_memory_mib),
            ("worker_rss", self.worker_rss_mib),
            ("worker_native_allocations", self.worker_native_allocations_mib),
            ("worker_backend_cache", self.worker_backend_cache_mib),
            ("allocatable_memory", self.allocatable_memory_mib),
        ):
            if value is not None:
                row[key] = value
        if self.telemetry_quality:
            row["observed_at"] = self.telemetry_observed_at
        if self.allocatable_basis:
            row["allocatable_basis"] = self.allocatable_basis
        if self.allocatable_basis_source:
            row["allocatable_basis_source"] = self.allocatable_basis_source
        if self.overhead_profile_measured:
            row["overhead_profile_measured"] = True
            row["overhead_profile_device_id"] = self.overhead_profile_device_id
            row["overhead_profile_confidence"] = self.overhead_profile_confidence
            row["overhead_profile_sample_count"] = self.overhead_profile_sample_count
        return row


def reserve_breakdown(
    kind: str,
    *,
    kv_mib: float = 0.0,
    mobile_worker_overhead_mib: float = 0.0,
) -> ReserveBreakdown:
    return ReserveBreakdown(
        safety_reserve_mib=float(safety_margin_mib(kind)),
        kv_reserve_mib=float(kv_mib),
        compute_buffers_mib=float(COMPUTE_BUFFER_MIB),
        rpc_overhead_mib=float(RPC_OVERHEAD_MIB),
        mobile_worker_overhead_mib=float(mobile_worker_overhead_mib),
    )


def _prepare_devices(
    raw_devices: list[dict],
    *,
    handshake_failed: set[str],
) -> list[dict]:
    rows: list[dict] = []
    for dev in raw_devices:
        row = dict(dev)
        if endpoint_handshake_failed(row, handshake_failed):
            row["online"] = False
            row["worker"] = "down"
        rows.append(row)
    return rows


def _memory_metadata_for_row(row: Mapping[str, Any]) -> dict[str, Any]:
    cap_raw = row.get("memory_cap")
    cap = dict(cap_raw) if isinstance(cap_raw, Mapping) else None
    source_raw = row.get("memory_source")
    source = str(source_raw).strip() if source_raw not in (None, "") else ""
    observed_at = row.get("memory_observed_at")
    fresh_raw = row.get("memory_fresh")
    fresh = fresh_raw if isinstance(fresh_raw, bool) else None
    if cap is not None:
        if observed_at is None:
            observed_at = cap.get("observed_at")
        if fresh is None and isinstance(cap.get("fresh"), bool):
            fresh = bool(cap.get("fresh"))
        if not source:
            if cap.get("applied"):
                source = "os_memory_cap"
            elif cap.get("source"):
                source = str(cap.get("source"))
    return {
        "memory_source": source,
        "memory_observed_at": observed_at,
        "memory_fresh": fresh,
        "memory_cap": cap,
    }


def _mobile_evidence_kwargs(dev: Mapping[str, Any], *, kv_mib: float = 0.0) -> dict[str, Any]:
    """Contract/admission fields for an EndpointMemoryAccount from one row."""
    admission = mobile_rpc_policy.mobile_admission_budget(
        dev,
        kv_mib=kv_mib,
        compute_buffers_mib=float(COMPUTE_BUFFER_MIB),
        rpc_overhead_mib=float(RPC_OVERHEAD_MIB),
        safety_margin_mib=float(safety_margin_mib(str(dev.get("kind") or "phone"))),
    )
    reserves = admission.get("reserves") or {}
    return {
        "telemetry_quality": str(admission.get("telemetry_quality") or ""),
        "telemetry_observed_at": admission.get("observed_at"),
        "telemetry_quality_reason": str(admission.get("telemetry_quality_reason") or ""),
        "physical_memory_mib": admission.get("physical_memory"),
        "system_available_memory_mib": admission.get("system_available_memory"),
        "worker_rss_mib": admission.get("worker_rss"),
        "worker_native_allocations_mib": admission.get("worker_native_allocations"),
        "worker_backend_cache_mib": admission.get("worker_backend_cache"),
        "allocatable_memory_mib": admission.get("allocatable_memory"),
        "allocatable_basis": str(admission.get("allocatable_basis") or ""),
        "allocatable_basis_source": str(admission.get("allocatable_basis_source") or ""),
        "peak_worker_overhead_mib": float(admission.get("peak_worker_overhead_mib") or 0.0),
        "overhead_margin_mib": float(admission.get("overhead_margin_mib") or 0.0),
        "mobile_min_reserve_mib": float(reserves.get("mobile_min_reserve_mib") or 0.0),
        "overhead_profile_measured": bool(admission.get("profile_measured")),
        "overhead_profile_device_id": admission.get("profile_device_id"),
        "overhead_profile_confidence": admission.get("profile_confidence"),
        "overhead_profile_sample_count": admission.get("profile_sample_count"),
        "deficit_mib": float(admission.get("deficit_mib") or 0.0),
        "sustained_qualified": bool(admission.get("sustained_qualified")),
    }


def _account_endpoints_impl(
    raw_devices: list[dict],
    *,
    phone_hosts: set[str] | None = None,
    online_endpoints: set[str] | None = None,
    handshake_failed_endpoints: set[str] | None = None,
    kv_mib_total: float = 0.0,
    host_memory: Mapping[str, Any] | None = None,
    endpoint_hosts: Mapping[str, str] | None = None,
    default_reserve_mib: float = 0.0,
) -> tuple[list[EndpointMemoryAccount], dict[str, Any]]:
    handshake_failed = {e for e in (handshake_failed_endpoints or set()) if e}
    prepared = _prepare_devices(raw_devices, handshake_failed=handshake_failed)
    host_memory_meta: dict[str, Any] = {}
    if host_memory is not None:
        prepared, host_memory_meta = apply_host_memory_caps(
            prepared,
            host_memory,
            endpoint_hosts=endpoint_hosts,
            default_reserve_mib=default_reserve_mib,
            phone_hosts=phone_hosts,
        )

    mobile_policy = mobile_rpc_policy.policy_metadata()
    mobile_enabled = bool(mobile_policy.get("enabled"))
    mobile_overhead_source = str(mobile_policy.get("overhead_source") or "")
    rpc_rows, _mobile_rows = partition_mobile_devices(
        prepared,
        phone_hosts=phone_hosts,
        endpoint_hosts=endpoint_hosts,
        mobile_rpc_enabled=mobile_enabled,
    )
    eligible, excluded = build_budgets(
        rpc_rows,
        phone_hosts=phone_hosts,
        kv_mib_total=float(kv_mib_total),
        online_endpoints=online_endpoints,
    )
    by_endpoint: dict[str, BackendBudget] = {device_uid(b): b for b in eligible + excluded}

    # Re-classify handshake failures that build_budgets labeled offline
    for b in excluded:
        src = next((d for d in rpc_rows if str(d.get("endpoint")) == b.endpoint), None)
        if src and endpoint_handshake_failed(src, handshake_failed):
            b.excluded_reason = HANDSHAKE_FAILED

    n_online = len(eligible)
    kv_each = (float(kv_mib_total) / n_online) if n_online else 0.0

    accounts: list[EndpointMemoryAccount] = []
    seen_pc = 0
    for dev in prepared:
        endpoint = str(dev.get("endpoint") or "")
        total = int(_as_number(dev.get("total_mib")) or 0)
        free = int(_as_number(dev.get("free_mib")) or 0)
        mobile = is_mobile_device(
            dev,
            phone_hosts=phone_hosts,
            endpoint_hosts=endpoint_hosts,
        )
        qualified_mobile = (
            _qualified_mobile_device(dev, phone_hosts=phone_hosts)
            if mobile
            else False
        )
        if mobile and not (mobile_enabled and qualified_mobile):
            kind = str(dev.get("kind") or "").strip().lower() or "phone"
            if kind not in MOBILE_UNIFIED_KINDS:
                kind = "phone"
            host = resolve_device_host(dev, endpoint_hosts) or _host_of(endpoint)
            shared_group = f"unified:{host}" if host else "unified:"
            reserves = reserve_breakdown(kind, kv_mib=0.0)
            hs = endpoint_handshake_failed(dev, handshake_failed)
            worker_up = endpoint_worker_online(dev, online_endpoints)
            if hs:
                reason = HANDSHAKE_FAILED
            elif not worker_up:
                reason = OFFLINE_REASON
            elif not qualified_mobile:
                reason = MOBILE_CANDIDATE_REASON
            else:
                _dcode, disabled_reason = mobile_rpc_policy.mobile_placement_disabled_reason()
                reason = disabled_reason or mobile_rpc_policy.MOBILE_RPC_DISABLED_REASON
            basis_mib, basis_source = mobile_rpc_policy.mobile_memory_basis_mib(
                dev,
                fallback_free_mib=free,
            )
            meta = _memory_metadata_for_row(dev)
            mobile_evidence = _mobile_evidence_kwargs(dev)
            accounts.append(
                EndpointMemoryAccount(
                    endpoint=endpoint,
                    kind=kind,
                    deployable=False,
                    physical_total_mib=total,
                    reported_free_mib=free,
                    allocatable_mib=0.0,
                    weight_budget_mib=0.0,
                    reserves=reserves,
                    shared_group=shared_group,
                    excluded_reason=reason,
                    exclusion=_exclusion_kind(reason),
                    mobile_candidate=True,
                    mobile=True,
                    memory_basis_mib=basis_mib,
                    memory_basis_source=basis_source,
                    mobile_worker_overhead_source=(
                        mobile_overhead_source
                        if qualified_mobile and not hs and worker_up
                        else ""
                    ),
                    **mobile_evidence,
                    **meta,
                )
            )
            continue

        kind, seen_pc = classify(endpoint, total, seen_pc, phone_hosts)
        budget = by_endpoint.get(device_uid(dev))
        reserves = reserve_breakdown(kind, kv_mib=kv_each)
        meta = _memory_metadata_for_row(dev)
        if budget is not None:
            kind = budget.kind
            reserves = reserve_breakdown(
                kind,
                kv_mib=kv_each,
                mobile_worker_overhead_mib=budget.mobile_worker_overhead_mib,
            )
            deployable = budget in eligible
            reason = "" if deployable else budget.excluded_reason
            alloc = budget.usable_mib if deployable else 0.0
            accounts.append(
                EndpointMemoryAccount(
                    endpoint=endpoint,
                    kind=kind,
                    deployable=deployable,
                    physical_total_mib=budget.total_mib,
                    reported_free_mib=budget.free_mib,
                    allocatable_mib=alloc,
                    weight_budget_mib=alloc,
                    reserves=reserves,
                    shared_group=budget.shared_group,
                    excluded_reason=reason,
                    exclusion=_exclusion_kind(reason),
                    mobile=bool(budget.mobile),
                    memory_basis_mib=budget.memory_basis_mib,
                    memory_basis_source=budget.memory_basis_source,
                    mobile_worker_overhead_source=budget.mobile_worker_overhead_source,
                    telemetry_quality=budget.telemetry_quality,
                    telemetry_observed_at=budget.telemetry_observed_at,
                    telemetry_quality_reason=budget.telemetry_quality_reason,
                    physical_memory_mib=budget.physical_memory_mib,
                    system_available_memory_mib=budget.system_available_memory_mib,
                    worker_rss_mib=budget.worker_rss_mib,
                    worker_native_allocations_mib=budget.worker_native_allocations_mib,
                    worker_backend_cache_mib=budget.worker_backend_cache_mib,
                    allocatable_memory_mib=budget.allocatable_memory_mib,
                    allocatable_basis=budget.allocatable_basis,
                    allocatable_basis_source=budget.allocatable_basis_source,
                    peak_worker_overhead_mib=budget.peak_worker_overhead_mib,
                    overhead_margin_mib=budget.overhead_margin_mib,
                    mobile_min_reserve_mib=budget.mobile_min_reserve_mib,
                    overhead_profile_measured=budget.overhead_profile_measured,
                    overhead_profile_device_id=budget.overhead_profile_device_id,
                    overhead_profile_confidence=budget.overhead_profile_confidence,
                    overhead_profile_sample_count=budget.overhead_profile_sample_count,
                    deficit_mib=budget.deficit_mib,
                    sustained_qualified=budget.sustained_qualified,
                    **meta,
                )
            )
            continue

        # Row not seen by build_budgets (should not happen) — still report.
        worker_up = endpoint_worker_online(dev, online_endpoints)
        hs = endpoint_handshake_failed(dev, handshake_failed)
        if hs:
            reason = HANDSHAKE_FAILED
        elif not worker_up:
            reason = OFFLINE_REASON
        else:
            reason = ""
        basis_mib = float(free)
        basis_source = "free_mib"
        overhead_mib = 0.0
        overhead_source = ""
        if mobile:
            basis_mib, basis_source = mobile_rpc_policy.mobile_memory_basis_mib(
                dev,
                fallback_free_mib=free,
            )
            if mobile_enabled and qualified_mobile:
                overhead_mib = float(mobile_policy.get("worker_overhead_mib") or 0.0)
                overhead_source = mobile_overhead_source
        alloc = (
            usable_mib(
                free,
                total,
                kind=kind,
                kv_mib=kv_each,
                mobile_worker_overhead_mib=overhead_mib,
                memory_basis_mib=basis_mib,
            )
            if worker_up and not hs
            else 0.0
        )
        deployable = bool(reason == "" and alloc > 0)
        if not deployable and not reason and alloc <= 0:
            reason = "No usable memory after reserves"
        reserves = reserve_breakdown(
            kind,
            kv_mib=kv_each,
            mobile_worker_overhead_mib=overhead_mib,
        )
        accounts.append(
            EndpointMemoryAccount(
                endpoint=endpoint,
                kind=kind,
                deployable=deployable,
                physical_total_mib=total,
                reported_free_mib=free,
                allocatable_mib=alloc if deployable else 0.0,
                weight_budget_mib=alloc if deployable else 0.0,
                reserves=reserves,
                shared_group="",
                excluded_reason=reason,
                exclusion=_exclusion_kind(reason),
                mobile=mobile,
                memory_basis_mib=basis_mib,
                memory_basis_source=basis_source,
                mobile_worker_overhead_source=overhead_source,
                **meta,
            )
        )
    return accounts, host_memory_meta


def account_endpoints(
    raw_devices: list[dict],
    *,
    phone_hosts: set[str] | None = None,
    online_endpoints: set[str] | None = None,
    handshake_failed_endpoints: set[str] | None = None,
    kv_mib_total: float = 0.0,
    host_memory: Mapping[str, Any] | None = None,
    endpoint_hosts: Mapping[str, str] | None = None,
    default_reserve_mib: float = 0.0,
) -> list[EndpointMemoryAccount]:
    """Per-backend memory view aligned with layer_split.build_budgets."""
    accounts, _host_memory = _account_endpoints_impl(
        raw_devices,
        phone_hosts=phone_hosts,
        online_endpoints=online_endpoints,
        handshake_failed_endpoints=handshake_failed_endpoints,
        kv_mib_total=kv_mib_total,
        host_memory=host_memory,
        endpoint_hosts=endpoint_hosts,
        default_reserve_mib=default_reserve_mib,
    )
    return accounts


def unified_reported_free_mib(accounts: list[EndpointMemoryAccount]) -> float:
    """Sum reported free without double-counting unified memory pools."""
    counted: set[str] = set()
    total = 0.0
    for row in accounts:
        if row.shared_group.startswith("unified:"):
            if row.shared_group in counted:
                continue
            counted.add(row.shared_group)
            group_free = max(
                r.reported_free_mib
                for r in accounts
                if r.shared_group == row.shared_group
            )
            total += group_free
        else:
            total += row.reported_free_mib
    return total


@dataclass
class ClusterCapacitySummary:
    endpoints: list[EndpointMemoryAccount] = field(default_factory=list)
    kv_mib_total: float = 0.0
    model_weight_mib: float | None = None
    prediction_mib: float = 0.0
    host_memory: dict[str, Any] = field(default_factory=dict)
    coordinator: CoordinatorMemoryAccount | None = None

    @property
    def deployable_endpoints(self) -> list[EndpointMemoryAccount]:
        return [e for e in self.endpoints if e.deployable and not e.mobile_candidate]

    @property
    def mobile_candidates(self) -> list[EndpointMemoryAccount]:
        return [e for e in self.endpoints if e.mobile_candidate]

    @property
    def physical_total_mib(self) -> float:
        return float(sum(e.physical_total_mib for e in self.deployable_endpoints))

    @property
    def reported_free_mib(self) -> float:
        return unified_reported_free_mib(self.endpoints)

    @property
    def reported_free_deployable_mib(self) -> float:
        return unified_reported_free_mib(self.deployable_endpoints)

    @property
    def allocatable_mib(self) -> float:
        return float(sum(e.allocatable_mib for e in self.deployable_endpoints))

    @property
    def weight_capacity_mib(self) -> float:
        return self.allocatable_mib

    @property
    def mobile_reported_free_mib(self) -> float:
        return unified_reported_free_mib(self.mobile_candidates)

    @property
    def coordinator_mapped_mib(self) -> float:
        return (
            float(self.coordinator.mapped_model_mib)
            if self.coordinator is not None
            else 0.0
        )

    @property
    def rpc_model_weight_mib(self) -> float | None:
        if self.model_weight_mib is None:
            return None
        return max(
            0.0,
            float(self.model_weight_mib)
            - self.coordinator_mapped_mib
            - float(self.prediction_mib or 0.0),
        )

    def need_mib(self) -> float | None:
        rpc_weight = self.rpc_model_weight_mib
        if rpc_weight is None:
            return None
        return rpc_weight + float(self.kv_mib_total)

    def sufficient_for_model(self) -> bool | None:
        need = self.need_mib()
        if need is None:
            return None
        if self.coordinator is not None and (
            self.coordinator.mapped_model_mib > 0
            or self.coordinator.draft_model_mib > 0
        ):
            if not self.coordinator.capacity_checked:
                # Coordinator mapped weights are required; do not claim fit
                # without coordinator memory evidence (fail closed).
                return False
            if not self.coordinator.fits:
                return False
        return self.allocatable_mib + 1e-6 >= need

    def as_dict(self) -> dict[str, Any]:
        deployable = self.deployable_endpoints
        reserves = ReserveBreakdown(0, 0, 0, 0, 0)
        seen_unified_pools: set[str] = set()
        for row in deployable:
            group = str(row.shared_group or "")
            dedup_pool = group.startswith("unified:") and group in seen_unified_pools
            if group.startswith("unified:"):
                seen_unified_pools.add(group)
            reserves = ReserveBreakdown(
                reserves.safety_reserve_mib
                + (0.0 if dedup_pool else row.reserves.safety_reserve_mib),
                reserves.kv_reserve_mib + row.reserves.kv_reserve_mib,
                reserves.compute_buffers_mib + row.reserves.compute_buffers_mib,
                reserves.rpc_overhead_mib + row.reserves.rpc_overhead_mib,
                reserves.mobile_worker_overhead_mib
                + (
                    0.0
                    if dedup_pool
                    else row.reserves.mobile_worker_overhead_mib
                ),
            )
        excluded = [e.as_dict() for e in self.endpoints if not e.deployable]
        mobile = self.mobile_candidates
        memory_sources: dict[str, int] = {}
        for endpoint in self.endpoints:
            source = endpoint.memory_source
            if source:
                memory_sources[source] = memory_sources.get(source, 0) + 1
        cap_evidence = [
            {
                "endpoint": endpoint.endpoint,
                "kind": endpoint.kind,
                **dict(endpoint.memory_cap),
            }
            for endpoint in self.endpoints
            if endpoint.memory_cap is not None
        ]
        policy_meta = mobile_rpc_policy.policy_metadata()
        return {
            "physical_total_mib": round(
                sum(e.physical_total_mib for e in self.endpoints),
                2,
            ),
            "reported_free_mib": round(self.reported_free_mib, 2),
            "reported_free_deployable_mib": round(self.reported_free_deployable_mib, 2),
            "allocatable_mib": round(self.allocatable_mib, 2),
            "weight_capacity_mib": round(self.weight_capacity_mib, 2),
            "kv_mib": round(float(self.kv_mib_total), 2),
            "model_weight_mib": self.model_weight_mib,
            "rpc_model_weight_mib": self.rpc_model_weight_mib,
            "prediction_mib": round(float(self.prediction_mib or 0.0), 3),
            "coordinator": (
                self.coordinator.as_dict() if self.coordinator is not None else None
            ),
            "need_mib": round(self.need_mib(), 2) if self.need_mib() is not None else None,
            "sufficient_for_model": self.sufficient_for_model(),
            "deployable_count": len(deployable),
            "excluded_count": len(excluded),
            "safety_reserve_mib": round(reserves.safety_reserve_mib, 2),
            "kv_reserve_mib": round(reserves.kv_reserve_mib, 2),
            "compute_buffers_mib": round(reserves.compute_buffers_mib, 2),
            "rpc_overhead_mib": round(reserves.rpc_overhead_mib, 2),
            "mobile_worker_overhead_mib": round(reserves.mobile_worker_overhead_mib, 2),
            "mobile_rpc_policy": policy_meta,
            "mobile_min_layer_share": policy_meta.get("mobile_min_layer_share"),
            "mobile_min_layer_share_source": policy_meta.get(
                "mobile_min_layer_share_source"
            ),
            "memory_sources": memory_sources,
            "memory_cap_evidence": cap_evidence,
            "host_memory": dict(self.host_memory),
            "mobile_candidate_count": len(mobile),
            "mobile_reported_free_mib": round(self.mobile_reported_free_mib, 2),
            "mobile_candidates": [e.as_dict() for e in mobile],
            "endpoints": [e.as_dict() for e in self.endpoints],
            "excluded": excluded,
        }


def cluster_capacity(
    raw_devices: list[dict],
    *,
    phone_hosts: set[str] | None = None,
    online_endpoints: set[str] | None = None,
    configured_endpoints: list[str] | set[str] | None = None,
    handshake_failed_endpoints: set[str] | None = None,
    kv_mib_total: float = 0.0,
    model_weight_mib: float | None = None,
    host_memory: Mapping[str, Any] | None = None,
    endpoint_hosts: Mapping[str, str] | None = None,
    default_reserve_mib: float = 0.0,
    model_sizes: Any = None,
    coordinator_mapped_mib: float = 0.0,
    coordinator_available_mib: float | None = None,
    coordinator_os_reserve_mib: float | None = None,
    coordinator_reserve_mib: float | None = None,
    coordinator_compute_output_buffers_mib: float | None = None,
    coordinator_buffers_mib: float | None = None,
    coordinator_output_buffers_mib: float | None = None,
    coordinator_total_mib: float | None = None,
    coordinator_kind: str = "pc-cpu",
    coordinator_source: str = "",
    coordinator_draft_model_mib: float | None = None,
) -> ClusterCapacitySummary:
    """Full cluster capacity snapshot for dashboard / API state.

    When coordinator/CPU-mapped model weights are known, pass either
    ``model_sizes`` (GGUFInfo/ModelSizeTable/mapping) or explicit
    ``coordinator_mapped_mib``.  ``model_weight_mib`` is treated as the total
    model weight including mapped weights, so only
    ``total - coordinator_mapped`` is charged against RPC allocatable memory.
    Embedding weights are never double-charged to RPC devices.
    """
    inferred = infer_handshake_failed_endpoints(
        list(configured_endpoints or ()),
        raw_devices,
        online_endpoints=online_endpoints,
    )
    handshake = set(handshake_failed_endpoints or set()) | inferred
    devices = list(raw_devices)
    seen_eps = {str(d.get("endpoint") or "") for d in devices}
    for ep in handshake:
        if ep and ep not in seen_eps:
            devices.append(
                {
                    "endpoint": ep,
                    "total_mib": 0,
                    "free_mib": 0,
                    "rpc_status": HANDSHAKE_FAILED,
                }
            )
    endpoints, host_meta = _account_endpoints_impl(
        devices,
        phone_hosts=phone_hosts,
        online_endpoints=online_endpoints,
        handshake_failed_endpoints=handshake,
        kv_mib_total=kv_mib_total,
        host_memory=host_memory,
        endpoint_hosts=endpoint_hosts,
        default_reserve_mib=default_reserve_mib,
    )
    mapped_mib = float(coordinator_mapped_mib or 0.0)
    prediction_mib = 0.0
    if model_sizes is not None:
        partition = split_model_weight_memory(model_sizes)
        if not mapped_mib:
            mapped_mib = partition.coordinator_mapped_mib
        prediction_mib = float(partition.prediction_mib)
        if model_weight_mib is None:
            model_weight_mib = partition.total_mib
    coordinator_account: CoordinatorMemoryAccount | None = None
    if (
        mapped_mib > 0
        or coordinator_available_mib is not None
        or coordinator_draft_model_mib is not None
        or coordinator_os_reserve_mib is not None
        or coordinator_reserve_mib is not None
        or coordinator_compute_output_buffers_mib is not None
        or coordinator_buffers_mib is not None
        or coordinator_output_buffers_mib is not None
        or coordinator_total_mib is not None
    ):
        coordinator_account = coordinator_memory_requirement(
            mapped_mib,
            available_mib=coordinator_available_mib,
            os_reserve_mib=coordinator_os_reserve_mib,
            reserve_mib=coordinator_reserve_mib,
            compute_output_buffers_mib=coordinator_compute_output_buffers_mib,
            compute_buffers_mib=coordinator_buffers_mib,
            output_buffers_mib=coordinator_output_buffers_mib,
            total_mib=coordinator_total_mib,
            kind=coordinator_kind,
            source=coordinator_source,
            draft_model_mib=float(coordinator_draft_model_mib or 0.0),
        )
    return ClusterCapacitySummary(
        endpoints=endpoints,
        kv_mib_total=float(kv_mib_total),
        model_weight_mib=model_weight_mib,
        prediction_mib=prediction_mib,
        host_memory=host_meta,
        coordinator=coordinator_account,
    )