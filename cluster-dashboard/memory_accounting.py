#!/usr/bin/env python3
"""Explicit memory accounting for Compute Kombinat cluster capacity.

Distinguishes physical totals, reported free, and allocatable weight budget
after safety / KV / RPC / compute reserves. Unified phone RAM is not summed
twice across backends on the same host.

Deployable capacity counts only online RPC workers; endpoints marked offline
or HANDSHAKE_FAILED are excluded.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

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

ExclusionKind = Literal["offline", "handshake_failed", "no_usable_memory", "shared_pool_exhausted", ""]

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
    if "usable memory" in reason.lower():
        return "no_usable_memory"
    if "shared" in reason.lower():
        return "shared_pool_exhausted"
    return ""


@dataclass
class ReserveBreakdown:
    safety_reserve_mib: float
    kv_reserve_mib: float
    compute_buffers_mib: float
    rpc_overhead_mib: float

    @property
    def total_mib(self) -> float:
        return (
            self.safety_reserve_mib
            + self.kv_reserve_mib
            + self.compute_buffers_mib
            + self.rpc_overhead_mib
        )

    def as_dict(self) -> dict[str, float]:
        return {
            "safety_reserve_mib": round(self.safety_reserve_mib, 2),
            "kv_reserve_mib": round(self.kv_reserve_mib, 2),
            "compute_buffers_mib": round(self.compute_buffers_mib, 2),
            "rpc_overhead_mib": round(self.rpc_overhead_mib, 2),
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

    def as_dict(self) -> dict[str, Any]:
        return {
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
            **self.reserves.as_dict(),
        }


def reserve_breakdown(kind: str, *, kv_mib: float = 0.0) -> ReserveBreakdown:
    return ReserveBreakdown(
        safety_reserve_mib=float(safety_margin_mib(kind)),
        kv_reserve_mib=float(kv_mib),
        compute_buffers_mib=float(COMPUTE_BUFFER_MIB),
        rpc_overhead_mib=float(RPC_OVERHEAD_MIB),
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


def account_endpoints(
    raw_devices: list[dict],
    *,
    phone_hosts: set[str] | None = None,
    online_endpoints: set[str] | None = None,
    handshake_failed_endpoints: set[str] | None = None,
    kv_mib_total: float = 0.0,
) -> list[EndpointMemoryAccount]:
    """Per-backend memory view aligned with layer_split.build_budgets."""
    handshake_failed = {e for e in (handshake_failed_endpoints or set()) if e}
    prepared = _prepare_devices(raw_devices, handshake_failed=handshake_failed)
    eligible, excluded = build_budgets(
        prepared,
        phone_hosts=phone_hosts,
        kv_mib_total=float(kv_mib_total),
        online_endpoints=online_endpoints,
    )
    by_endpoint: dict[str, BackendBudget] = {device_uid(b): b for b in eligible + excluded}

    # Re-classify handshake failures that build_budgets labeled offline
    for b in excluded:
        src = next((d for d in prepared if str(d.get("endpoint")) == b.endpoint), None)
        if src and endpoint_handshake_failed(src, handshake_failed):
            b.excluded_reason = HANDSHAKE_FAILED

    n_online = len(eligible)
    kv_each = (float(kv_mib_total) / n_online) if n_online else 0.0

    accounts: list[EndpointMemoryAccount] = []
    seen_pc = 0
    for dev in prepared:
        endpoint = str(dev.get("endpoint") or "")
        total = int(dev.get("total_mib") or 0)
        free = int(dev.get("free_mib") or 0)
        kind, seen_pc = classify(endpoint, total, seen_pc, phone_hosts)
        budget = by_endpoint.get(device_uid(dev))
        reserves = reserve_breakdown(kind, kv_mib=kv_each)
        if budget is not None:
            kind = budget.kind
            reserves = reserve_breakdown(kind, kv_mib=kv_each)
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
        alloc = (
            usable_mib(free, total, kind=kind, kv_mib=kv_each)
            if worker_up and not hs
            else 0.0
        )
        deployable = bool(reason == "" and alloc > 0)
        if not deployable and not reason and alloc <= 0:
            reason = "No usable memory after reserves"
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
            )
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

    @property
    def deployable_endpoints(self) -> list[EndpointMemoryAccount]:
        return [e for e in self.endpoints if e.deployable]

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

    def need_mib(self) -> float | None:
        if self.model_weight_mib is None:
            return None
        return float(self.model_weight_mib) + float(self.kv_mib_total)

    def sufficient_for_model(self) -> bool | None:
        need = self.need_mib()
        if need is None:
            return None
        return self.allocatable_mib + 1e-6 >= need

    def as_dict(self) -> dict[str, Any]:
        deployable = self.deployable_endpoints
        reserves = ReserveBreakdown(0, 0, 0, 0)
        for row in deployable:
            reserves = ReserveBreakdown(
                reserves.safety_reserve_mib + row.reserves.safety_reserve_mib,
                reserves.kv_reserve_mib + row.reserves.kv_reserve_mib,
                reserves.compute_buffers_mib + row.reserves.compute_buffers_mib,
                reserves.rpc_overhead_mib + row.reserves.rpc_overhead_mib,
            )
        excluded = [e.as_dict() for e in self.endpoints if not e.deployable]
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
            "need_mib": round(self.need_mib(), 2) if self.need_mib() is not None else None,
            "sufficient_for_model": self.sufficient_for_model(),
            "deployable_count": len(deployable),
            "excluded_count": len(excluded),
            "safety_reserve_mib": round(reserves.safety_reserve_mib, 2),
            "kv_reserve_mib": round(reserves.kv_reserve_mib, 2),
            "compute_buffers_mib": round(reserves.compute_buffers_mib, 2),
            "rpc_overhead_mib": round(reserves.rpc_overhead_mib, 2),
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
) -> ClusterCapacitySummary:
    """Full cluster capacity snapshot for dashboard / API state."""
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
    endpoints = account_endpoints(
        devices,
        phone_hosts=phone_hosts,
        online_endpoints=online_endpoints,
        handshake_failed_endpoints=handshake,
        kv_mib_total=kv_mib_total,
    )
    return ClusterCapacitySummary(
        endpoints=endpoints,
        kv_mib_total=float(kv_mib_total),
        model_weight_mib=model_weight_mib,
    )