#!/usr/bin/env python3
"""Adaptive Layer Scheduler for Compute Kombinat.

Distributes transformer layers across *online* RPC devices using memory
budgets and measured (or unknown) per-layer costs. GPU memory is never
arbitrarily boosted. Offline workers receive no layers.

Public entry points:
  - schedule_layers(...)  — full placement plan
  - with_shares(...)      — compat wrapper used by server/distributed
"""

from __future__ import annotations

import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from envfile import env
import membership_policy as _membership_policy
import mobile_rpc_policy
import mobile_runtime
import mobile_policy
from launch_plan import (
    SCHEDULE_MODE_COLLECTIVE,
    SCHEDULE_MODE_CORE,
    canonical_device_sort_key,
    normalize_schedule_mode,
    phone_minimum_layers,
    phone_quota_percent,
)

SSH_HOST = env("SSH_HOST")
LLAMA_CLI = env("LLAMA_CLI")
RPC_ENDPOINTS = env("RPC_ENDPOINTS")
MODEL = env("MODEL_PATH")

PHONE_HOST = env("PHONE_HOST")
PC_HOST = env("PC_HOST")
PC_ENDPOINT = env("PC_ENDPOINT")
SERVER_ENDPOINT = env("SERVER_ENDPOINT")
SERVER_PROBE_HOST = env("SERVER_PROBE_HOST")
SERVER_PROBE_PORT = int(env("SERVER_PROBE_PORT", "50053") or "50053")
SERVER_HOSTS = {host.strip() for host in env("SERVER_HOSTS").split(",") if host.strip()}


def _normalized_endpoint_value(endpoint: str) -> str:
    text = str(endpoint or "").strip()
    host, sep, port = text.rpartition(":")
    if not sep or not port.isdigit():
        return text.lower()
    host = host.strip("[]").lower()
    if host == "localhost":
        host = "127.0.0.1"
    return f"{host}:{int(port)}"


def _endpoint_host_port(endpoint: str) -> tuple[str, int | None]:
    host, sep, port = str(endpoint or "").strip().rpartition(":")
    host = (host if sep else str(endpoint or "")).strip("[]").lower()
    if host == "localhost":
        host = "127.0.0.1"
    return host, int(port) if sep and port.isdigit() else None

GPU_KINDS = {"gpu", "server-gpu", "phone", "extra-gpu", "unified"}
UNIFIED_KINDS = {"phone", "unified"}

# Default safety margins (MiB). Hardware-specific overrides go in SAFETY_BY_KIND.
MEMORY_OVERHEAD_MIB = int(env("MEMORY_OVERHEAD_MIB", "512") or "512")
SAFETY_BY_KIND: dict[str, int] = {
    "phone": int(env("PHONE_SAFETY_MIB", "768") or "768"),
    "unified": int(env("PHONE_SAFETY_MIB", "768") or "768"),
    "gpu": int(env("GPU_SAFETY_MIB", "384") or "384"),
    "server-gpu": int(env("GPU_SAFETY_MIB", "384") or "384"),
    "extra-gpu": int(env("GPU_SAFETY_MIB", "384") or "384"),
}

# RPC / compute buffer overhead subtracted from usable weight budget.
RPC_OVERHEAD_MIB = float(env("RPC_OVERHEAD_MIB", "128") or "128")
COMPUTE_BUFFER_MIB = float(env("COMPUTE_BUFFER_MIB", "192") or "192")

# When no measured per-layer time exists, use a neutral unit cost.
# Callers must not invent GPU-name multipliers; unknown stays equal.
DEFAULT_LAYER_MS = 1.0
DEFAULT_RPC_HOP_MS = float(env("DEFAULT_RPC_HOP_MS", "8") or "8")

ScheduleMode = Literal[
    "fastest", "max_capacity", "balanced", "all_workers", "collective", "core"
]


class InsufficientCapacity(Exception):
    """The model does not fit in the free memory devices actually have."""

    def __init__(self, need_mib: float, have_mib: float, detail: str = ""):
        self.need_mib = need_mib
        self.have_mib = have_mib
        self.detail = detail
        msg = f"Need {need_mib:.0f} MiB but only {have_mib:.0f} MiB is free after overhead."
        if detail:
            msg = f"{msg} {detail}"
        super().__init__(msg)


@dataclass
class BackendBudget:
    endpoint: str
    kind: str
    id: str = ""
    total_mib: int = 0
    free_mib: int = 0
    usable_mib: float = 0.0  # weight budget after reserves
    # Weight budget before KV reserve; used to recompute the KV share for a
    # selected device subset so scheduler and admission agree.
    base_usable_mib: float | None = None
    shared_group: str = ""  # hosts sharing one physical RAM pool
    layer_ms: float | None = None  # measured; None = unknown (neutral)
    rpc_rtt_ms: float | None = None
    online: bool = True
    excluded_reason: str = ""
    excluded_code: str = ""
    device_key_value: str = ""
    canonical_sort_key: tuple[Any, ...] = ()
    mobile: bool = False
    platform: str = ""
    protocol: dict[str, Any] = field(default_factory=dict)
    qualified: bool = True
    qualification_state: str = ""
    lifecycle_stage: str = ""
    memory_basis_mib: float | None = None
    memory_basis_source: str = ""
    mobile_worker_overhead_mib: float = 0.0
    mobile_worker_overhead_source: str = ""
    # Per-device mobile memory contract / admission evidence.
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
    peak_worker_overhead_mib: float = 0.0
    overhead_margin_mib: float = 0.0
    mobile_min_reserve_mib: float = 0.0
    overhead_profile_measured: bool = False
    overhead_profile_device_id: str | None = None
    overhead_profile_confidence: float | None = None
    overhead_profile_sample_count: int | None = None
    overhead_profile_updated_at: Any = None
    mobile_reserves: dict[str, Any] = field(default_factory=dict)
    deficit_mib: float = 0.0
    sustained_qualified: bool = False
    allocatable_basis_source: str = ""

    @property
    def device_key(self) -> str:
        """Stable host/backend identity used for measured performance data."""
        if self.device_key_value:
            return self.device_key_value
        return device_uid(self)


@dataclass
class PlacementPlan:
    ok: bool
    mode: ScheduleMode
    tensor_split: str = ""
    devices: list[dict[str, Any]] = field(default_factory=list)
    excluded: list[dict[str, str]] = field(default_factory=list)
    n_layers: int = 0
    estimated_time_ms: float | None = None
    rpc_overhead_ms: float | None = None
    weight_mib: float = 0.0
    kv_mib: float = 0.0
    need_mib: float = 0.0
    have_mib: float = 0.0
    error: str = ""
    min_devices: int = 2
    qualified_phones: int = 0
    phone_min_layers: int = 0
    phone_quota_percent: int = 0
    phone_quota_total_layers: int = 0
    profile: str = ""
    mobile_rpc_policy: dict[str, Any] = field(default_factory=dict)
    mobile_min_layer_share: float = 0.0
    mobile_min_layer_share_source: str = ""

    def as_dict(self) -> dict[str, Any]:
        mobile_policy = dict(
            self.mobile_rpc_policy or mobile_rpc_policy.policy_metadata()
        )
        mobile_policy["mobile_min_layer_share"] = self.mobile_min_layer_share
        mobile_policy["mobile_min_layer_share_source"] = (
            self.mobile_min_layer_share_source
        )
        return {
            "ok": self.ok,
            "mode": self.mode,
            "profile": self.profile or self.mode,
            "tensor_split": self.tensor_split,
            "devices": self.devices,
            "excluded": self.excluded,
            "n_layers": self.n_layers,
            "estimated_time_ms": self.estimated_time_ms,
            "rpc_overhead_ms": self.rpc_overhead_ms,
            "weight_mib": self.weight_mib,
            "kv_mib": self.kv_mib,
            "need_mib": self.need_mib,
            "have_mib": self.have_mib,
            "error": self.error,
            "min_devices": self.min_devices,
            "qualified_phones": self.qualified_phones,
            "phone_min_layers": self.phone_min_layers,
            "phone_quota_percent": self.phone_quota_percent,
            "phone_quota_total_layers": self.phone_quota_total_layers,
            "phone_quota": {
                "qualified_phones": self.qualified_phones,
                "percent_per_phone": self.phone_quota_percent,
                "min_layers_per_phone": self.phone_min_layers,
                "total_min_layers": self.phone_quota_total_layers,
                "min_layer_share": self.mobile_min_layer_share,
                "min_layer_share_source": self.mobile_min_layer_share_source,
            },
            "mobile_rpc_policy": mobile_policy,
            "mobile_rpc_enabled": bool(mobile_policy.get("enabled")),
            "mobile_worker_overhead_mib": mobile_policy.get("worker_overhead_mib"),
            "mobile_worker_overhead_source": mobile_policy.get("overhead_source"),
            "mobile_worker_overhead_by_backend": {
                str(row.get("device_key") or row.get("endpoint") or row.get("id") or ""): {
                    "peak_worker_overhead_mib": row.get("peak_worker_overhead_mib"),
                    "overhead_margin_mib": row.get("overhead_margin_mib"),
                    "mobile_worker_overhead_mib": row.get("mobile_worker_overhead_mib"),
                    "mobile_worker_overhead_source": row.get("mobile_worker_overhead_source"),
                    "overhead_profile_measured": row.get("overhead_profile_measured"),
                    "telemetry_quality": row.get("telemetry_quality"),
                    "allocatable_basis": row.get("allocatable_basis"),
                    "allocatable_basis_source": row.get("allocatable_basis_source"),
                }
                for row in list(self.devices) + list(self.excluded)
                if isinstance(row, dict) and row.get("mobile")
            },
            "mobile_min_layer_share": self.mobile_min_layer_share,
            "mobile_min_layer_share_source": self.mobile_min_layer_share_source,
            "allow_mobile_placement": mobile_policy.get("allow_mobile_placement"),
            "mobile_min_reserve_mib": mobile_policy.get("mobile_min_reserve_mib"),
            "mobile_overhead_margin_mib": mobile_policy.get("mobile_overhead_margin_mib"),
            "mobile_max_layer_share": mobile_policy.get("mobile_max_layer_share"),
            "mobile_max_layer_share_qualified": mobile_policy.get(
                "mobile_max_layer_share_qualified"
            ),
            "automatic_fallback": mobile_policy.get("automatic_fallback"),
            "mobile_canary_size": mobile_policy.get("mobile_canary_size"),
            "mobile_canary_model": mobile_policy.get("mobile_canary_model"),
            "mobile_canary_context": mobile_policy.get("mobile_canary_context"),
            "predicted": True,
        }


def safety_margin_mib(kind: str) -> int:
    return SAFETY_BY_KIND.get(kind, MEMORY_OVERHEAD_MIB)


def usable_mib(
    free_mib: int,
    total_mib: int,
    *,
    kind: str = "cpu",
    kv_mib: float = 0.0,
    compute_buffers_mib: float = COMPUTE_BUFFER_MIB,
    rpc_overhead_mib: float = RPC_OVERHEAD_MIB,
    mobile_worker_overhead_mib: float = 0.0,
    memory_basis_mib: float | None = None,
) -> float:
    """Usable memory for model weights on one backend.

    M = basis - overhead - safety - KV share - buffers/RPC
    The basis is ``free_mib`` for ordinary workers and the explicit
    ``allocatable_mib`` (falling back to free) for mobile workers. Mobile
    workers additionally subtract the measured fixed worker overhead. Zero
    basis stays zero; total is never a fallback.
    """
    del total_mib
    basis = float(free_mib) if memory_basis_mib is None else float(memory_basis_mib)
    if basis <= 0:
        return 0.0
    return mobile_rpc_policy.compute_usable_weight_budget_mib(
        memory_basis_mib=basis,
        safety_reserve_mib=safety_margin_mib(kind),
        kv_reserve_mib=kv_mib,
        compute_buffers_mib=compute_buffers_mib,
        rpc_overhead_mib=rpc_overhead_mib,
        mobile_worker_overhead_mib=mobile_worker_overhead_mib,
    )


def ssh(remote: str, timeout: float = 120) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=15",
            SSH_HOST,
            remote,
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _is_gpu_pool_mib(total_mib: int) -> bool:
    """Dedicated VRAM pools are much smaller than host RAM RPC backends."""
    return 0 < total_mib < 8000


def classify(
    endpoint: str,
    total_mib: int,
    seen_pc: int,
    phone_hosts: set[str] | None = None,
) -> tuple[str, int]:
    """Return (kind, updated seen_pc count for this PC)."""
    host = endpoint.rsplit(":", 1)[0]
    phones = {h for h in (phone_hosts or set()) if h}
    if PHONE_HOST:
        phones.add(PHONE_HOST)
    if host in phones:
        return "phone", seen_pc
    is_gpu = _is_gpu_pool_mib(total_mib)
    endpoint_text = str(endpoint or "").strip()
    host_norm, port = _endpoint_host_port(endpoint_text)
    if SERVER_ENDPOINT and _normalized_endpoint_value(endpoint_text) == _normalized_endpoint_value(SERVER_ENDPOINT):
        return ("server-gpu" if is_gpu else "server-cpu"), seen_pc
    if (
        SERVER_PROBE_HOST
        and host_norm == SERVER_PROBE_HOST.strip("[]").lower()
        and port == SERVER_PROBE_PORT
    ):
        return ("server-gpu" if is_gpu else "server-cpu"), seen_pc
    if (
        os.name != "nt"
        and host_norm in {"127.0.0.1", "localhost", "::1"}
        and port == SERVER_PROBE_PORT
    ):
        return ("server-gpu" if is_gpu else "server-cpu"), seen_pc
    if PC_ENDPOINT and _normalized_endpoint_value(endpoint_text) == _normalized_endpoint_value(PC_ENDPOINT):
        return ("gpu" if is_gpu else "pc-cpu"), seen_pc
    if host in SERVER_HOSTS:
        return ("server-gpu" if is_gpu else "server-cpu"), seen_pc
    if host == PC_HOST or host in {"127.0.0.1", "localhost"}:
        return ("gpu" if is_gpu else "pc-cpu"), seen_pc
    return ("extra-gpu" if is_gpu else "extra-cpu"), seen_pc


def resource_weight(kind: str, free_mib: int, total_mib: int) -> int:
    """Compat weight = usable MiB (no GPU boost). Exhausted devices weigh 0."""
    usable = usable_mib(free_mib, total_mib, kind=kind)
    return int(usable) if usable > 0 else 0


def _host_of(endpoint: str) -> str:
    return endpoint.rsplit(":", 1)[0]


def device_uid(dev: dict[str, Any] | BackendBudget) -> str:
    """Stable key for a logical RPC backend (hetero hosts expose multiple)."""
    if isinstance(dev, BackendBudget):
        if dev.device_key_value:
            return dev.device_key_value
        endpoint, rid = dev.endpoint, dev.id
    else:
        explicit = str(
            dev.get("device_key")
            or dev.get("persistent_device_key")
            or dev.get("backend_id")
            or ""
        ).strip()
        if explicit:
            return explicit
        endpoint = str(dev.get("endpoint") or "")
        rid = str(dev.get("id") or "")
    return f"{endpoint}|{rid}" if rid else endpoint


def _shared_group(endpoint: str, kind: str, device_id: str = "") -> str:
    """CPU+GPU on phones / unified memory share one physical pool."""
    host = _host_of(endpoint)
    if kind in UNIFIED_KINDS:
        return f"unified:{host}"
    if device_id:
        return f"device:{endpoint}:{device_id}"
    return f"device:{endpoint}"


def _scaled_base_usable(budget: BackendBudget, scale: float) -> None:
    if budget.base_usable_mib is not None:
        budget.base_usable_mib *= scale


def _apply_shared_memory_caps(budgets: list[BackendBudget]) -> None:
    """Do not double-count shared mobile RAM across backends on one phone."""
    by_group: dict[str, list[BackendBudget]] = {}
    for b in budgets:
        if b.shared_group.startswith("unified:"):
            by_group.setdefault(b.shared_group, []).append(b)
    for group, members in by_group.items():
        if len(members) <= 1:
            continue
        # Cap the sum of usable budgets to the max memory basis among members
        # (single physical pool), then scale proportionally. Explicit
        # allocatable_mib on mobile rows is preferred over raw free_mib.
        pool = max(
            float(m.memory_basis_mib)
            if m.memory_basis_mib is not None
            else float(m.free_mib)
            for m in members
        )
        # One safety pass and one measured mobile worker overhead pass for the
        # shared physical pool.
        pool_overhead = max(
            (float(m.mobile_worker_overhead_mib) for m in members),
            default=0.0,
        )
        # Safety reserve and measured mobile worker overhead are charged once
        # per physical unified pool. Compute/RPC buffers are charged per
        # logical backend slot, matching memory_admission's shared-pool math.
        member_count = len(members)
        pool_min_reserve = max(
            (float(m.mobile_min_reserve_mib or 0.0) for m in members),
            default=0.0,
        )
        pool_usable = mobile_rpc_policy.compute_usable_weight_budget_mib(
            memory_basis_mib=float(pool),
            safety_reserve_mib=safety_margin_mib(members[0].kind),
            kv_reserve_mib=0.0,
            compute_buffers_mib=COMPUTE_BUFFER_MIB * member_count,
            rpc_overhead_mib=RPC_OVERHEAD_MIB * member_count,
            mobile_worker_overhead_mib=pool_overhead,
            min_reserve_mib=pool_min_reserve,
        )
        current = sum(m.usable_mib for m in members)
        if current <= pool_usable + 1e-6 or current <= 0:
            continue
        scale = pool_usable / current
        for m in members:
            m.usable_mib *= scale
            _scaled_base_usable(m, scale)


def build_budgets(
    raw: list[dict],
    *,
    phone_hosts: set[str] | None = None,
    kv_mib_total: float = 0.0,
    online_endpoints: set[str] | None = None,
    layer_ms_by_endpoint: dict[str, float] | None = None,
    rtt_by_endpoint: dict[str, float] | None = None,
    layer_ms_by_device: dict[str, float] | None = None,
    rtt_by_device: dict[str, float] | None = None,
    require_phone_qualification: bool = False,
    expected_protocol: str | None = None,
) -> tuple[list[BackendBudget], list[BackendBudget]]:
    """Return (eligible online budgets, excluded budgets)."""
    devices: list[BackendBudget] = []
    excluded: list[BackendBudget] = []
    seen_pc = 0
    mobile_policy = mobile_rpc_policy.policy_metadata()
    mobile_rpc_on = bool(mobile_policy.get("enabled"))
    mobile_overhead_configured = float(mobile_policy.get("worker_overhead_mib") or 0.0)
    mobile_overhead_source = str(mobile_policy.get("overhead_source") or "")
    n_online = 0
    # Split KV reserve across online devices later; first pass counts online.
    tentative: list[BackendBudget] = []
    raw_by_budget: dict[int, dict] = {}
    for dev in raw:
        endpoint = str(dev["endpoint"])
        total = int(dev.get("total_mib") or 0)
        free = int(dev.get("free_mib") or 0)
        explicit_kind = str(
            dev.get("kind")
            or dev.get("device_kind")
            or dev.get("backend_kind")
            or ""
        ).strip().lower()
        if explicit_kind:
            kind = explicit_kind
        else:
            kind, seen_pc = classify(endpoint, total, seen_pc, phone_hosts)
        # Mobile unified-memory rows must use the phone safety reserve and
        # unified:<host> shared group even if an older caller labeled them
        # extra-gpu/extra-cpu before qualification.
        phones = {str(h) for h in (phone_hosts or set()) if str(h or "").strip()}
        if PHONE_HOST:
            phones.add(str(PHONE_HOST))
        if (
            dev.get("mobile")
            or dev.get("phone")
            or _host_of(endpoint) in phones
        ) and kind not in UNIFIED_KINDS:
            kind = "phone"
        online = True
        if online_endpoints is not None:
            online = endpoint in online_endpoints or _host_of(endpoint) in {
                _host_of(e) for e in online_endpoints
            }
        # Explicit offline flag from caller
        if dev.get("online") is False or dev.get("worker") == "down":
            online = False
        dev_id = str(dev.get("id") or "")
        key = device_uid(dev)
        qualification = _membership_policy.device_rpc_qualification(
            dev,
            expected_protocol=expected_protocol,
            phone_hosts=phone_hosts,
            strict_phone_qualification=require_phone_qualification,
        )
        budget = BackendBudget(
            endpoint=endpoint,
            kind=kind,
            id=dev_id,
            total_mib=total,
            free_mib=free,
            shared_group=_shared_group(endpoint, kind, dev_id),
            device_key_value=key,
            layer_ms=(layer_ms_by_device or {}).get(
                key,
                (layer_ms_by_endpoint or {}).get(endpoint),
            ),
            rpc_rtt_ms=(rtt_by_device or {}).get(
                key,
                (rtt_by_endpoint or {}).get(endpoint),
            ),
            online=online,
            canonical_sort_key=canonical_device_sort_key(
                dev, endpoint=endpoint, kind=kind
            ),
            mobile=bool(
                qualification.get("mobile")
                or kind in {"phone", "unified"}
                or mobile_rpc_policy.is_mobile_row(dev, phone_hosts=phone_hosts)
            ),
            platform=str(
                dev.get("platform") or dev.get("os") or dev.get("os_name") or ""
            ).strip(),
            protocol=dict(qualification.get("protocol") or {}),
            qualified=bool(qualification.get("qualified")),
            qualification_state=str(qualification.get("qualification_state") or ""),
        )
        tentative.append(budget)
        raw_by_budget[id(budget)] = dev
        if online:
            n_online += 1

    # Canonical order is established before shared caps, KV shares, subset
    # masks and tie-breaking run, so every input permutation schedules the same
    # physical assignment for the same persistent device identities.
    tentative.sort(key=lambda budget: budget.canonical_sort_key)
    kv_each = (kv_mib_total / n_online) if n_online else 0.0
    for budget in tentative:
        if not budget.online:
            budget.excluded_reason = "RPC worker offline"
            budget.excluded_code = "offline"
            budget.lifecycle_stage = "Reachable"
            budget.usable_mib = 0.0
            excluded.append(budget)
            continue
        if budget.mobile:
            runtime_exclusion = mobile_runtime.monitor_exclusion_info(
                raw_by_budget.get(id(budget), {})
            )
            if runtime_exclusion is not None:
                budget.excluded_code = str(
                    runtime_exclusion.get("code")
                    or mobile_rpc_policy.MOBILE_DRAINED_CODE
                )
                budget.excluded_reason = str(
                    runtime_exclusion.get("reason")
                    or "mobile worker temporarily unavailable"
                )
                budget.lifecycle_stage = "Memory verified"
                budget.usable_mib = 0.0
                budget.deficit_mib = float(budget.mobile_worker_overhead_mib or 0.0)
                excluded.append(budget)
                continue
        if not budget.qualified:
            reason = str(
                (budget.protocol or {}).get("reason")
                or (budget.protocol or {}).get("detail")
                or ("Phone awaiting qualification" if budget.mobile else "RPC qualification required")
            )
            if budget.protocol.get("status") == "mismatch":
                budget.excluded_code = "rpc_protocol_mismatch"
                budget.lifecycle_stage = "Protocol compatible"
            elif budget.mobile:
                budget.excluded_code = "phone_awaiting_qualification"
                budget.lifecycle_stage = "RPC qualified"
                reason = "Phone awaiting qualification"
            else:
                budget.excluded_code = "rpc_unqualified"
                budget.lifecycle_stage = "RPC qualified"
            budget.excluded_reason = reason
            budget.usable_mib = 0.0
            excluded.append(budget)
            continue
        if budget.mobile:
            raw_row = raw_by_budget.get(id(budget), {})
            if not mobile_rpc_on:
                disabled_code, disabled_reason = mobile_rpc_policy.mobile_placement_disabled_reason()
                budget.excluded_code = disabled_code or mobile_rpc_policy.MOBILE_RPC_DISABLED_CODE
                budget.excluded_reason = disabled_reason or mobile_rpc_policy.MOBILE_RPC_DISABLED_REASON
                budget.lifecycle_stage = "RPC qualified"
                budget.usable_mib = 0.0
                budget.memory_basis_source = "mobile_placement_disabled_by_policy"
                budget.mobile_worker_overhead_mib = 0.0
                budget.mobile_worker_overhead_source = mobile_overhead_source
                excluded.append(budget)
                continue
            runtime_exclusion = mobile_runtime.monitor_exclusion_info(raw_row)
            if runtime_exclusion is not None:
                budget.excluded_code = str(
                    runtime_exclusion.get("code")
                    or mobile_rpc_policy.MOBILE_DRAINED_CODE
                )
                budget.excluded_reason = str(
                    runtime_exclusion.get("reason")
                    or "mobile worker temporarily unavailable"
                )
                budget.lifecycle_stage = "Memory verified"
                budget.usable_mib = 0.0
                budget.deficit_mib = float(budget.free_mib)
                excluded.append(budget)
                continue
            admission = mobile_rpc_policy.mobile_admission_budget(
                raw_row,
                kv_mib=kv_each,
                compute_buffers_mib=COMPUTE_BUFFER_MIB,
                rpc_overhead_mib=RPC_OVERHEAD_MIB,
                safety_margin_mib=safety_margin_mib(budget.kind),
            )
            budget.telemetry_quality = str(admission.get("telemetry_quality") or "")
            budget.telemetry_observed_at = admission.get("observed_at")
            budget.telemetry_quality_reason = str(admission.get("telemetry_quality_reason") or "")
            budget.physical_memory_mib = admission.get("physical_memory")
            budget.system_available_memory_mib = admission.get("system_available_memory")
            budget.worker_rss_mib = admission.get("worker_rss")
            budget.worker_native_allocations_mib = admission.get("worker_native_allocations")
            budget.worker_backend_cache_mib = admission.get("worker_backend_cache")
            budget.allocatable_memory_mib = admission.get("allocatable_memory")
            budget.allocatable_basis = str(admission.get("allocatable_basis") or "")
            budget.allocatable_basis_source = str(
                admission.get("allocatable_basis_source") or ""
            )
            budget.peak_worker_overhead_mib = float(admission.get("peak_worker_overhead_mib") or 0.0)
            budget.overhead_margin_mib = float(admission.get("overhead_margin_mib") or 0.0)
            budget.mobile_min_reserve_mib = float(
                (admission.get("reserves") or {}).get("mobile_min_reserve_mib") or 0.0
            )
            budget.mobile_worker_overhead_mib = float(
                admission.get("mobile_worker_overhead_mib") or 0.0
            )
            budget.mobile_worker_overhead_source = str(
                admission.get("mobile_worker_overhead_source") or ""
            )
            budget.memory_basis_mib = admission.get("memory_basis_mib")
            budget.memory_basis_source = str(admission.get("memory_basis_source") or "")
            budget.mobile_reserves = dict(admission.get("reserves") or {})
            budget.overhead_profile_measured = bool(admission.get("profile_measured"))
            budget.overhead_profile_device_id = admission.get("profile_device_id")
            budget.overhead_profile_confidence = admission.get("profile_confidence")
            budget.overhead_profile_sample_count = admission.get("profile_sample_count")
            budget.overhead_profile_updated_at = admission.get("profile_updated_at")
            budget.sustained_qualified = bool(admission.get("sustained_qualified"))
            if admission.get("excluded_code"):
                budget.excluded_code = str(admission.get("excluded_code"))
                budget.excluded_reason = str(admission.get("excluded_reason") or "")
                budget.usable_mib = 0.0
                budget.base_usable_mib = 0.0
                budget.deficit_mib = float(admission.get("deficit_mib") or 0.0)
                budget.lifecycle_stage = "Memory verified"
                excluded.append(budget)
                continue
            budget.usable_mib = float(admission.get("usable_mib") or 0.0)
            budget.base_usable_mib = float(admission.get("base_usable_mib") or 0.0)
            budget.deficit_mib = float(admission.get("deficit_mib") or 0.0)
            budget.lifecycle_stage = "Available"
            devices.append(budget)
            continue
        basis_mib = float(budget.free_mib)
        basis_source = "free_mib"
        mobile_overhead = 0.0
        overhead_source = ""
        budget.memory_basis_mib = basis_mib
        budget.memory_basis_source = basis_source
        budget.mobile_worker_overhead_mib = mobile_overhead
        budget.mobile_worker_overhead_source = overhead_source
        budget.base_usable_mib = usable_mib(
            budget.free_mib,
            budget.total_mib,
            kind=budget.kind,
            kv_mib=0.0,
            mobile_worker_overhead_mib=mobile_overhead,
            memory_basis_mib=basis_mib,
        )
        budget.usable_mib = usable_mib(
            budget.free_mib,
            budget.total_mib,
            kind=budget.kind,
            kv_mib=kv_each,
            mobile_worker_overhead_mib=mobile_overhead,
            memory_basis_mib=basis_mib,
        )
        if budget.usable_mib <= 0:
            budget.excluded_reason = "No usable memory after reserves"
            budget.excluded_code = "no_usable_memory"
            budget.lifecycle_stage = "Memory verified"
            excluded.append(budget)
            continue
        budget.lifecycle_stage = "Available"
        devices.append(budget)

    _apply_shared_memory_caps(devices)
    # Drop anything zeroed by shared-cap
    kept: list[BackendBudget] = []
    for b in devices:
        if b.usable_mib <= 1e-6:
            b.excluded_reason = b.excluded_reason or "Shared-memory pool exhausted"
            b.excluded_code = b.excluded_code or "shared_pool_exhausted"
            b.lifecycle_stage = b.lifecycle_stage or "Memory verified"
            excluded.append(b)
        else:
            kept.append(b)
    return kept, excluded


def _layer_sizes(n_layers: int, weight_mib: float, layer_sizes_mib: list[float] | None) -> list[float]:
    if layer_sizes_mib and len(layer_sizes_mib) == n_layers:
        return [float(x) for x in layer_sizes_mib]
    if n_layers <= 0:
        return []
    each = weight_mib / n_layers
    return [each] * n_layers


def _prefix_sums(sizes: list[float]) -> list[float]:
    out = [0.0]
    for s in sizes:
        out.append(out[-1] + s)
    return out


def _range_mib(prefix: list[float], start: int, end: int) -> float:
    """Weight MiB for layers [start, end)."""
    return prefix[end] - prefix[start]


def _device_cost_ms(budget: BackendBudget, n_layers_on_device: int) -> float:
    ms = budget.layer_ms if budget.layer_ms is not None else DEFAULT_LAYER_MS
    return ms * n_layers_on_device


def _rpc_cost_ms(left: BackendBudget, right: BackendBudget) -> float:
    """Communication cost of a partition boundary between two devices."""
    if left.endpoint == right.endpoint:
        return 0.0
    samples = [x for x in (left.rpc_rtt_ms, right.rpc_rtt_ms) if x is not None]
    if samples:
        return float(sum(samples) / len(samples))
    return DEFAULT_RPC_HOP_MS


def _score_plan(
    mode: ScheduleMode,
    budgets: list[BackendBudget],
    cuts: list[int],
    sizes: list[float],
    prefix: list[float],
) -> tuple[float, float, float]:
    """Return (objective, compute_ms, rpc_ms). Lower objective is better for speed modes."""
    n = len(sizes)
    # cuts: boundaries, length = len(budgets)+1, cuts[0]=0, cuts[-1]=n
    compute = 0.0
    rpc = 0.0
    mem_slack = 0.0
    used_fractions: list[float] = []
    total_weight = float(prefix[n]) if n < len(prefix) else max(1.0, sum(sizes))
    for i, b in enumerate(budgets):
        a, c = cuts[i], cuts[i + 1]
        layers = c - a
        if layers <= 0:
            continue
        need = _range_mib(prefix, a, c)
        if need > b.usable_mib + 1e-6:
            return (math.inf, compute, rpc)
        mem_slack += b.usable_mib - need
        used_fractions.append(need / total_weight if total_weight > 0 else 0.0)
        compute += _device_cost_ms(b, layers)
        if i + 1 < len(budgets) and cuts[i + 1] < n and cuts[i + 1] > cuts[i]:
            # boundary to next device that also has layers
            for j in range(i + 1, len(budgets)):
                if cuts[j + 1] > cuts[j]:
                    rpc += _rpc_cost_ms(b, budgets[j])
                    break
    # Without per-device timing data, speed objectives are all equal for any
    # cut using the same devices.  Break those ties symmetrically instead of
    # letting input device order choose a pathological 1,1,1,rest layout that
    # can overload a single CPU worker and trigger swap/timeout.
    imbalance = 0.0
    if len(used_fractions) > 1:
        ideal = 1.0 / len(used_fractions)
        imbalance = sum((fraction - ideal) ** 2 for fraction in used_fractions)
    total = compute + rpc
    if mode == "fastest":
        return (total + 1e-6 * imbalance, compute, rpc)
    if mode == "max_capacity":
        # Prefer more slack (negative for min objective), break exact ties
        # with an even weight distribution.
        return (-mem_slack + total * 1e-6 + 1e-6 * imbalance, compute, rpc)
    if mode == "balanced":
        # Trade speed vs headroom vs fewer hops; strongly avoid placing most
        # of the model on one worker when an even split fits.
        hops = sum(1 for i in range(len(budgets) - 1) if cuts[i + 1] > cuts[i] and cuts[i + 2] > cuts[i + 1])
        return (
            total - 0.15 * mem_slack + 2.0 * hops + 20.0 * imbalance,
            compute,
            rpc,
        )
    if mode == "collective":
        # Every qualified machine participates; optimize speed above mandatory
        # phone floors while preferring an even distribution without timings.
        return (total + 20.0 * imbalance, compute, rpc)
    # all_workers / core: minimize time, then prefer an even weight
    # distribution when timing is unavailable.
    return (total + 1e-6 * imbalance, compute, rpc)


def _enumerate_contiguous(
    budgets: list[BackendBudget],
    sizes: list[float],
    mode: ScheduleMode,
    *,
    require_all: bool,
    min_devices: int,
    kv_mib_total: float = 0.0,
    min_layers_by_key: dict[str, int] | None = None,
    max_layers_by_key: dict[str, int] | None = None,
    required_phone_keys: set[str] | None = None,
) -> tuple[list[BackendBudget], list[int], float, float, float] | None:
    """Bounded enumeration of contiguous layer partitions.

    Returns (selected_budgets, cuts, objective, compute_ms, rpc_ms) or None.
    cuts has length len(selected)+1 with cuts[0]=0, cuts[-1]=n_layers.
    Mandatory qualified-phone floors are enforced per selected device and
    qualified phones are never silently dropped.
    """
    n = len(sizes)
    if n <= 0 or not budgets:
        return None
    prefix = _prefix_sums(sizes)
    m = len(budgets)
    best: tuple[list[BackendBudget], list[int], float, float, float] | None = None
    min_map = min_layers_by_key or {}
    max_map = max_layers_by_key or {}
    required_phones = set(required_phone_keys or ())

    def consider(raw_selected: list[BackendBudget]) -> None:
        nonlocal best
        k = len(raw_selected)
        if min_devices >= 2 and k < 2:
            return
        if k < min_devices:
            return
        if require_all and k != m:
            return
        if required_phones:
            selected_keys_now = {budget.device_key for budget in raw_selected}
            if not required_phones <= selected_keys_now:
                return
        # Admission reserves the KV cache only on the selected placement
        # devices (kv_total / k), not across every online worker. Recompute
        # each candidate subset's usable budgets the same way so previews
        # cannot schedule a subset that admission later rejects.
        selected: list[BackendBudget] = []
        for budget in raw_selected:
            base = (
                budget.base_usable_mib
                if budget.base_usable_mib is not None
                else budget.usable_mib
            )
            adjusted = max(0.0, float(base) - (float(kv_mib_total) / k if k else 0.0))
            if adjusted <= 1e-6:
                return
            if abs(adjusted - float(budget.usable_mib)) > 1e-9:
                updated_reserves = dict(budget.mobile_reserves or {})
                if updated_reserves:
                    kv_share = float(kv_mib_total) / k if k else 0.0
                    updated_reserves["kv_reserve_mib"] = kv_share
                    updated_reserves["reserves_total_mib"] = (
                        float(updated_reserves.get("mobile_worker_overhead_mib") or 0.0)
                        + float(updated_reserves.get("safety_reserve_mib") or 0.0)
                        + kv_share
                        + float(updated_reserves.get("compute_buffers_mib") or 0.0)
                        + float(updated_reserves.get("rpc_overhead_mib") or 0.0)
                        + float(updated_reserves.get("mobile_min_reserve_mib") or 0.0)
                    )
                selected.append(
                    replace(
                        budget,
                        usable_mib=adjusted,
                        mobile_reserves=updated_reserves,
                    )
                )
            else:
                selected.append(budget)
        mins = [max(0, int(min_map.get(budget.device_key, 0))) for budget in selected]
        maxes = [
            int(max_map[budget.device_key])
            if budget.device_key in max_map
            else n
            for budget in selected
        ]
        if sum(mins) > n:
            return
        if k == 1:
            if n < mins[0] or n > maxes[0]:
                return
            need = prefix[n]
            if need > selected[0].usable_mib + 1e-6:
                return
            cuts = [0, n]
            obj, comp, rpc = _score_plan(mode, selected, cuts, sizes, prefix)
            if math.isfinite(obj) and (best is None or obj < best[2]):
                best = (selected, cuts, obj, comp, rpc)
            return

        suffix_min = [0] * (k + 1)
        for index in range(k - 1, -1, -1):
            suffix_min[index] = suffix_min[index + 1] + mins[index]

        def rec(idx: int, start: int, cuts_so_far: list[int]) -> None:
            nonlocal best
            remaining_devices = k - idx
            if remaining_devices == 1:
                cuts = cuts_so_far + [n]
                ok = True
                for di in range(k):
                    a, c = cuts[di], cuts[di + 1]
                    if c - a < mins[di] or c - a > maxes[di]:
                        ok = False
                        break
                    if c <= a:
                        ok = False
                        break
                    if _range_mib(prefix, a, c) > selected[di].usable_mib + 1e-6:
                        ok = False
                        break
                if not ok:
                    return
                obj, comp, rpc = _score_plan(mode, selected, cuts, sizes, prefix)
                if math.isfinite(obj) and (best is None or obj < best[2]):
                    best = (selected, cuts, obj, comp, rpc)
                return
            max_end = min(n - suffix_min[idx + 1], start + max(1, maxes[idx]))
            min_end = start + max(1, mins[idx])
            for end in range(min_end, max_end + 1):
                if _range_mib(prefix, start, end) > selected[idx].usable_mib + 1e-6:
                    continue
                rec(idx + 1, end, cuts_so_far + [end])

        rec(0, 0, [0])

    if require_all or mode == "all_workers":
        consider(budgets)
    else:
        if m > 12:
            consider(budgets)
        else:
            for mask in range(1, 1 << m):
                selected = [budgets[i] for i in range(m) if mask & (1 << i)]
                if len(selected) < min_devices:
                    continue
                consider(selected)

    return best


def _mobile_budget_fields(budget: BackendBudget) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "memory_basis_mib": budget.memory_basis_mib,
        "memory_basis_source": budget.memory_basis_source,
        "mobile_worker_overhead_mib": budget.mobile_worker_overhead_mib,
        "mobile_worker_overhead_source": budget.mobile_worker_overhead_source,
        "peak_worker_overhead_mib": budget.peak_worker_overhead_mib,
        "overhead_margin_mib": budget.overhead_margin_mib,
        "mobile_min_reserve_mib": budget.mobile_min_reserve_mib,
        "mobile_reserves": dict(budget.mobile_reserves),
        "telemetry_quality": budget.telemetry_quality,
        "telemetry_observed_at": budget.telemetry_observed_at,
        "telemetry_quality_reason": budget.telemetry_quality_reason,
        "physical_memory_mib": budget.physical_memory_mib,
        "system_available_memory_mib": budget.system_available_memory_mib,
        "worker_rss_mib": budget.worker_rss_mib,
        "worker_native_allocations_mib": budget.worker_native_allocations_mib,
        "worker_backend_cache_mib": budget.worker_backend_cache_mib,
        "allocatable_memory_mib": budget.allocatable_memory_mib,
        "physical_memory": budget.physical_memory_mib,
        "system_available_memory": budget.system_available_memory_mib,
        "worker_rss": budget.worker_rss_mib,
        "worker_native_allocations": budget.worker_native_allocations_mib,
        "worker_backend_cache": budget.worker_backend_cache_mib,
        "allocatable_memory": budget.allocatable_memory_mib,
        "observed_at": budget.telemetry_observed_at,
        "allocatable_basis": budget.allocatable_basis,
        "allocatable_basis_source": budget.allocatable_basis_source,
        "memory_contract": {
            "physical_memory": budget.physical_memory_mib,
            "system_available_memory": budget.system_available_memory_mib,
            "worker_rss": budget.worker_rss_mib,
            "worker_native_allocations": budget.worker_native_allocations_mib,
            "worker_backend_cache": budget.worker_backend_cache_mib,
            "allocatable_memory": budget.allocatable_memory_mib,
            "observed_at": budget.telemetry_observed_at,
            "telemetry_quality": budget.telemetry_quality,
            "telemetry_quality_reason": budget.telemetry_quality_reason,
            "allocatable_basis": budget.allocatable_basis,
            "allocatable_basis_source": budget.allocatable_basis_source,
        },
        "overhead_profile_measured": budget.overhead_profile_measured,
        "overhead_profile_device_id": budget.overhead_profile_device_id,
        "overhead_profile_confidence": budget.overhead_profile_confidence,
        "overhead_profile_sample_count": budget.overhead_profile_sample_count,
        "overhead_profile_updated_at": budget.overhead_profile_updated_at,
        "sustained_qualified": budget.sustained_qualified,
        "usable_mib": budget.usable_mib,
        "deficit_mib": budget.deficit_mib,
    }
    return fields


def schedule_layers(
    raw_devices: list[dict],
    *,
    model_mib: float,
    n_layers: int,
    layer_sizes_mib: list[float] | None = None,
    mode: ScheduleMode = "fastest",
    ctx: int = 2048,
    kv_mib: float | None = None,
    phone_hosts: set[str] | None = None,
    online_endpoints: set[str] | None = None,
    layer_ms_by_endpoint: dict[str, float] | None = None,
    rtt_by_endpoint: dict[str, float] | None = None,
    layer_ms_by_device: dict[str, float] | None = None,
    rtt_by_device: dict[str, float] | None = None,
    min_devices: int = 2,
    require_phone_qualification: bool = False,
    expected_protocol: str | None = None,
) -> PlacementPlan:
    """Compute a contiguous layer placement for online RPC backends only."""
    normalized_mode = normalize_schedule_mode(mode) or str(mode or "fastest").strip().lower()
    if normalized_mode not in {
        "fastest", "max_capacity", "balanced", "all_workers", "collective", "core"
    }:
        normalized_mode = str(mode or "fastest").strip().lower() or "fastest"
    mode = normalized_mode  # type: ignore[assignment]
    profile_name = {
        "fastest": "express",
        "max_capacity": "maximum_capacity",
        "balanced": "balanced",
        "all_workers": "all_workers",
        "collective": "collective",
        "core": "core",
    }.get(mode, mode)
    if kv_mib is None:
        # Conservative placeholder when model profile is unavailable.
        kv_mib = max(32.0, (ctx / 2048.0) * 64.0)
    weight = float(model_mib)
    normalized_layers = max(0, int(n_layers))
    if layer_sizes_mib is not None and len(layer_sizes_mib) == normalized_layers and normalized_layers:
        profiled_weight = sum(float(size) for size in layer_sizes_mib)
        if not math.isclose(profiled_weight, weight, rel_tol=1e-6, abs_tol=1e-3):
            return PlacementPlan(
                ok=False,
                mode=mode,
                profile=profile_name,
                n_layers=normalized_layers,
                weight_mib=weight,
                kv_mib=float(kv_mib),
                need_mib=weight + float(kv_mib),
                error=(
                    "Layer sizes do not reconcile with total model weight: "
                    f"{profiled_weight:.3f} MiB vs {weight:.3f} MiB."
                ),
                min_devices=min_devices,
            )
    sizes = _layer_sizes(normalized_layers, weight, layer_sizes_mib)
    if not sizes:
        # Fallback: treat whole model as one synthetic block per split math
        sizes = [weight] if weight > 0 else []
        n_layers = len(sizes)

    eligible, excluded = build_budgets(
        raw_devices,
        phone_hosts=phone_hosts,
        kv_mib_total=float(kv_mib),
        online_endpoints=online_endpoints,
        layer_ms_by_endpoint=layer_ms_by_endpoint,
        rtt_by_endpoint=rtt_by_endpoint,
        layer_ms_by_device=layer_ms_by_device,
        rtt_by_device=rtt_by_device,
        require_phone_qualification=require_phone_qualification,
        expected_protocol=expected_protocol,
    )
    # Core is the desktop/Linux diagnostic fallback: qualified phones are
    # explicitly excluded instead of silently participating.
    if mode == "core":
        kept_core: list[BackendBudget] = []
        for budget in eligible:
            if budget.mobile:
                budget.excluded_reason = "Core diagnostic profile excludes phone workers"
                budget.excluded_code = "core_profile_excludes_mobile"
                budget.lifecycle_stage = "RPC qualified"
                budget.usable_mib = 0.0
                excluded.append(budget)
            else:
                kept_core.append(budget)
        eligible = kept_core
    have = sum(b.usable_mib for b in eligible)
    need = weight + float(kv_mib)  # informational
    plan = PlacementPlan(
        ok=False,
        mode=mode,
        profile=profile_name,
        n_layers=n_layers,
        weight_mib=weight,
        kv_mib=float(kv_mib),
        need_mib=need,
        have_mib=have,
        min_devices=min_devices,
        mobile_rpc_policy=mobile_rpc_policy.policy_metadata(),
        excluded=[
            {
                "id": e.id,
                "device_key": e.device_key,
                "endpoint": e.endpoint,
                "kind": e.kind,
                "reason": e.excluded_reason,
                "code": e.excluded_code,
                "excluded_reason": e.excluded_reason,
                "lifecycle_stage": e.lifecycle_stage,
                "mobile": bool(e.mobile),
                "phone": bool(e.mobile),
                "qualified": bool(e.qualified),
                "protocol": dict(e.protocol),
                "protocol_status": (e.protocol or {}).get("status", "unknown"),
                "rpc_protocol": (e.protocol or {}).get("detected"),
                **_mobile_budget_fields(e),
                "usable_mib": e.usable_mib,
            }
            for e in excluded
        ],
    )

    mobile_enabled = bool((plan.mobile_rpc_policy or {}).get("enabled"))
    qualified_phones = [b for b in eligible if b.mobile]
    qualified_phone_count = len(qualified_phones)
    phone_min_active = bool(qualified_phone_count and mobile_enabled)
    if phone_min_active:
        share_fraction = mobile_rpc_policy.mobile_min_layer_share(
            qualified_phone_count
        )
        share_source = mobile_rpc_policy.mobile_min_layer_share_source(
            qualified_phone_count
        )
        quota_percent = phone_quota_percent(qualified_phone_count)
        per_phone_min = (
            max(
                1,
                mobile_rpc_policy.mobile_min_layer_share_layers(
                    qualified_phone_count, n_layers
                ),
            )
            if n_layers > 0
            else 0
        )
    else:
        share_fraction = 0.0
        share_source = mobile_rpc_policy.mobile_min_layer_share_source(0)
        quota_percent = 0
        per_phone_min = 0
    total_phone_min = per_phone_min * qualified_phone_count
    plan.qualified_phones = qualified_phone_count
    plan.phone_min_layers = per_phone_min
    plan.phone_quota_percent = quota_percent
    plan.phone_quota_total_layers = total_phone_min
    plan.mobile_min_layer_share = share_fraction
    plan.mobile_min_layer_share_source = share_source
    if isinstance(plan.mobile_rpc_policy, dict):
        plan.mobile_rpc_policy["mobile_min_layer_share"] = share_fraction
        plan.mobile_rpc_policy["mobile_min_layer_share_source"] = share_source
    min_layers_by_key = {
        b.device_key: per_phone_min for b in qualified_phones
    }
    max_layers_by_key: dict[str, int] = {}
    phone_caps: dict[str, dict[str, Any]] = {}
    non_phone_eligible = [b for b in eligible if not b.mobile]
    if phone_min_active:
        policy_settings = mobile_policy.policy_settings()
        policy_sources = policy_settings.get("sources") or {}
        min_share_fraction = mobile_rpc_policy.mobile_min_layer_share(
            qualified_phone_count
        )
        sorted_layer_sizes = sorted(sizes)
        for phone in qualified_phones:
            sustained = bool(phone.sustained_qualified)
            cap_key = (
                "mobile_max_layer_share_qualified"
                if sustained
                else "mobile_max_layer_share"
            )
            cap_share = float(policy_settings.get(cap_key) or 0.0)
            cap_source = str(policy_sources.get(cap_key) or "default")
            max_share_layers = int(math.floor(n_layers * cap_share + 1e-9))
            if max_share_layers < per_phone_min:
                explicit_cap = cap_source != "default"
                if explicit_cap and cap_share + 1e-9 < min_share_fraction:
                    plan.error = (
                        "Mobile max layer share infeasible: configured "
                        f"{cap_key}={cap_share:g} ({cap_source}) allows at most "
                        f"{max_share_layers} layer(s) per phone for {n_layers} layers, "
                        f"below the mandatory minimum share {min_share_fraction:g} "
                        f"({per_phone_min} layer(s) per phone; source "
                        f"{share_source}). Raise {cap_key} or lower the minimum share."
                    )
                    return plan
                max_share_layers = per_phone_min
            if max_share_layers <= 0:
                plan.error = (
                    "Mobile max layer share infeasible: configured "
                    f"{cap_key}={cap_share:g} ({cap_source}) assigns zero whole "
                    f"layers per phone for {n_layers} available layers."
                )
                return plan
            fit_layers = 0
            fit_weight = 0.0
            for layer_size in sorted_layer_sizes:
                if fit_weight + layer_size <= phone.usable_mib + 1e-6:
                    fit_weight += layer_size
                    fit_layers += 1
                else:
                    break
            if fit_layers < per_phone_min:
                required_weight = sum(sorted_layer_sizes[:per_phone_min])
                deficit_weight = max(0.0, required_weight - phone.usable_mib)
                overhead_note = ""
                if phone.mobile_worker_overhead_mib:
                    overhead_note = (
                        f", peak mobile worker overhead {phone.peak_worker_overhead_mib:.0f} MiB"
                        f" (+ margin {phone.overhead_margin_mib:.0f} MiB)"
                        f" (source {phone.mobile_worker_overhead_source or 'configured'})"
                        f" applied to {phone.memory_basis_source or 'free_mib'} basis "
                        f"{float(phone.memory_basis_mib or 0):.0f} MiB, telemetry "
                        f"{phone.telemetry_quality or 'unknown'}"
                    )
                plan.error = (
                    "Phone layer quota memory deficit: insufficient allocatable memory "
                    f"on qualified phone {phone.endpoint} ({phone.kind}) — requires at "
                    f"least {per_phone_min} layer(s) (~{required_weight:.1f} MiB "
                    f"minimum weight) but only {phone.usable_mib:.1f} MiB is usable "
                    f"(shortfall {deficit_weight:.1f} MiB, complete layers fit "
                    f"{fit_layers}){overhead_note}; {quota_percent}% min share source "
                    f"{share_source}; {n_layers} layer(s) available in model. Free "
                    "memory, reduce context/KV, or remove the phone before deployment."
                )
                return plan
            effective_max = max(per_phone_min, min(max_share_layers, fit_layers))
            max_layers_by_key[phone.device_key] = effective_max
            phone_caps[phone.device_key] = {
                "share": cap_share,
                "share_source": cap_source,
                "share_layers": max_share_layers,
                "fit_layers": fit_layers,
                "effective_max_layers": effective_max,
                "sustained_qualified": sustained,
            }
    required_phone_keys = {b.device_key for b in qualified_phones}

    if have + 1e-6 < weight:
        detail = ""
        if mode == "all_workers":
            detail = (
                "ALL WORKERS mode cannot place the model: combined usable memory "
                "of every online worker is insufficient."
            )
        mobile_eligible = [b for b in eligible if b.mobile]
        excluded_mobile = [b for b in excluded if b.mobile]
        if mobile_eligible:
            policy_meta = plan.mobile_rpc_policy or mobile_rpc_policy.policy_metadata()
            detail = (
                f"{detail} Mobile workers are budgeted per device from allocatable "
                f"memory minus measured peak worker overhead + margin "
                f"(global default {float(policy_meta.get('worker_overhead_mib') or 0):.0f} "
                f"MiB, source {policy_meta.get('overhead_source')}); shortfall "
                f"{max(0.0, weight - have):.1f} MiB."
            ).strip()
            if phone_min_active:
                usable_phone_summary = ", ".join(
                    f"{phone.endpoint}={phone.usable_mib:.1f} MiB"
                    for phone in qualified_phones
                )
                detail = (
                    f"{detail} Phone min share {quota_percent}% (source {share_source}) "
                    f"requires at least {per_phone_min} layer(s) per qualified phone "
                    f"({total_phone_min} required of {n_layers} available layers); "
                    f"usable phone memory: {usable_phone_summary}."
                ).strip()
        elif excluded_mobile:
            excluded_summary = "; ".join(
                f"{b.endpoint}: {b.excluded_reason or b.excluded_code} "
                f"[{b.excluded_code}] usable={b.usable_mib:.1f} MiB "
                f"deficit={b.deficit_mib:.1f} MiB"
                for b in excluded_mobile
            )
            detail = f"{detail} Mobile device exclusions: {excluded_summary}".strip()
        elif any(
            b.mobile and b.excluded_code == mobile_rpc_policy.MOBILE_RPC_DISABLED_CODE
            for b in excluded
        ):
            detail = (
                f"{detail} Mobile placement disabled by operator policy: "
                f"{mobile_rpc_policy.MOBILE_RPC_DISABLED_REASON} "
                f"({mobile_rpc_policy.MOBILE_RPC_DISABLED_CODE})."
            ).strip()
        plan.error = str(InsufficientCapacity(weight, have, detail))
        return plan

    if phone_min_active:
        # Mandatory floors are validated before enumeration so deployment gets
        # an actionable deficit rather than silently dropping a qualified phone.
        if total_phone_min > n_layers:
            plan.error = (
                "Mandatory phone layer quota exceeds model layers: "
                f"{qualified_phone_count} qualified phone(s) x {per_phone_min} layer(s) "
                f"({quota_percent}% rounded up; min share source {share_source}) = "
                f"{total_phone_min} required layers, but only {n_layers} deployable "
                f"layers are available. Free/qualify fewer phones, lower "
                f"{mobile_rpc_policy.MIN_SHARE_ENV_KEYS[0]}, or use a model with more layers."
            )
            return plan
        if non_phone_eligible and total_phone_min + 1 > n_layers:
            plan.error = (
                "Mandatory phone layer quota leaves no layer for desktop/Linux workers: "
                f"{qualified_phone_count} qualified phone(s) require {per_phone_min} "
                f"layer(s) each = {total_phone_min} required of {n_layers} available "
                f"layers ({quota_percent}% min share source {share_source}), leaving "
                f"{max(0, n_layers - total_phone_min)} layer(s) for desktop workers. "
                "Reduce the phone count/quota or use a deeper model."
            )
            return plan
        smallest_layers = sorted(sizes)
        for phone in qualified_phones:
            minimum_weight = sum(smallest_layers[:per_phone_min])
            if minimum_weight > phone.usable_mib + 1e-6:
                deficit = minimum_weight - phone.usable_mib
                overhead_note = ""
                if phone.mobile_worker_overhead_mib:
                    overhead_note = (
                        f", mobile worker overhead {phone.mobile_worker_overhead_mib:.0f} MiB "
                        f"({phone.mobile_worker_overhead_source or 'configured'})"
                        f" applied to {phone.memory_basis_source or 'free_mib'} basis "
                        f"{float(phone.memory_basis_mib or 0):.0f} MiB"
                    )
                plan.error = (
                    "Phone layer quota memory deficit: qualified phone "
                    f"{phone.endpoint} ({phone.kind}) requires at least {per_phone_min} "
                    f"layer(s) (~{minimum_weight:.1f} MiB minimum weight) but only "
                    f"{phone.usable_mib:.1f} MiB is usable after reserves{overhead_note} (shortfall "
                    f"{deficit:.1f} MiB); {quota_percent}% min share source "
                    f"{share_source}; {n_layers} layer(s) available in model. Free "
                    "memory, reduce context/KV, or remove the phone before deployment."
                )
                return plan

    require_all = mode in {"all_workers", "collective"}
    effective_min = 1 if len(eligible) < 2 and min_devices >= 2 else min_devices
    # Distributed is mandatory when >=2 eligible exist
    if len(eligible) >= 2:
        effective_min = max(2, min_devices) if mode != "max_capacity" else min_devices
        if mode in {"all_workers", "collective"}:
            effective_min = len(eligible)

    # A contiguous split cannot use more devices than there are layers.  This
    # occurs for tiny catalog models where the heuristic layer count rounds to
    # one while the normal distributed policy asks for at least two workers.
    # Keep the distributed minimum for real models, but make the one-layer
    # preview schedulable on a single eligible worker instead of reporting a
    # misleading capacity failure.
    if mode not in {"all_workers", "collective"}:
        effective_min = min(effective_min, max(1, n_layers))

    result = _enumerate_contiguous(
        eligible,
        sizes,
        mode,
        require_all=require_all,
        min_devices=effective_min if mode not in {"all_workers", "collective"} else len(eligible),
        kv_mib_total=float(kv_mib),
        min_layers_by_key=min_layers_by_key,
        max_layers_by_key=max_layers_by_key,
        required_phone_keys=required_phone_keys,
    )

    if result is None and mode == "all_workers":
        plan.error = (
            "ALL WORKERS mode is infeasible: cannot place all layers across every "
            "online worker under current memory budgets."
        )
        return plan

    if result is None and mode == "collective":
        if qualified_phone_count:
            usable_phone_summary = ", ".join(
                f"{phone.endpoint}={phone.usable_mib:.1f} MiB"
                for phone in qualified_phones
            )
            plan.error = (
                "Collective mode cannot satisfy mandatory phone layer quota and "
                f"all-qualified participation: {qualified_phone_count} phone(s) require "
                f"at least {per_phone_min} layer(s) each ({total_phone_min} required of "
                f"{n_layers} available layers; {quota_percent}% min share source "
                f"{share_source}), but no contiguous memory-safe partition fits every "
                f"qualified machine (usable phone memory: {usable_phone_summary}). "
                "Free memory, reduce context/KV, or reduce the qualified phone count."
            )
        else:
            plan.error = (
                "Collective mode is infeasible: cannot place all layers across every "
                "qualified machine under current memory budgets."
            )
        return plan

    if result is None:
        # Relax to any valid distributed (or single if only one eligible)
        result = _enumerate_contiguous(
            eligible,
            sizes,
            mode,
            require_all=False,
            min_devices=min(2, max(1, n_layers)) if len(eligible) >= 2 else 1,
            kv_mib_total=float(kv_mib),
            min_layers_by_key=min_layers_by_key,
            max_layers_by_key=max_layers_by_key,
            required_phone_keys=required_phone_keys,
        )

    if result is None:
        if qualified_phone_count:
            usable_phone_summary = ", ".join(
                f"{phone.endpoint}={phone.usable_mib:.1f} MiB"
                for phone in qualified_phones
            )
            plan.error = (
                "Phone layer quota cannot be satisfied: no contiguous memory-safe "
                f"partition assigns at least {per_phone_min} layer(s) to each of "
                f"{qualified_phone_count} qualified phone(s) ({total_phone_min} required "
                f"of {n_layers} available layers; {quota_percent}% min share source "
                f"{share_source}; usable phone memory: {usable_phone_summary}). "
                "Mandatory phone floors exceed contiguous usable-memory placement. "
                "Free memory, reduce context/KV, or remove phones before deployment."
            )
        else:
            plan.error = str(InsufficientCapacity(weight, have, "No valid contiguous partition."))
        return plan

    selected, cuts, obj, comp, rpc = result
    plan.have_mib = sum(b.usable_mib for b in selected)
    prefix = _prefix_sums(sizes)
    assigned: list[dict[str, Any]] = []
    split_parts: list[int] = []
    for i, b in enumerate(selected):
        a, c = cuts[i], cuts[i + 1]
        layers = c - a
        need_i = _range_mib(prefix, a, c)
        share = (layers / n_layers) if n_layers else 0.0
        part = max(0, layers)  # tensor-split uses relative weights; layer counts work
        split_parts.append(part)
        protocol = dict(b.protocol or {})
        assigned_row = {
                "id": b.id,
                "device_key": b.device_key,
                "endpoint": b.endpoint,
                "kind": b.kind,
                "total_mib": b.total_mib,
                "free_mib": b.free_mib,
                "usable_mib": b.usable_mib,
                "weight_budget_mib": b.usable_mib,
                "weight": int(b.usable_mib),
                "share": share,
                "split": part,
                "layers": layers,
                "planned_layers": layers,
                "actual_layers": None,
                "layer_range": [a, c],
                "estimated_weight_mib": need_i,
                "memory_used_mib": need_i,
                "memory_available_mib": b.usable_mib,
                "memory_total_mib": b.total_mib,
                "memory_free_mib": b.free_mib,
                "memory_headroom_mib": max(0.0, float(b.usable_mib) - need_i),
                "layer_ms": b.layer_ms,
                "rpc_rtt_ms": b.rpc_rtt_ms,
                "shared_group": b.shared_group,
                "mobile": bool(b.mobile),
                "phone": bool(b.mobile),
                "qualified": bool(b.qualified),
                "protocol": protocol,
                "protocol_status": protocol.get("status", "unknown"),
                "rpc_protocol": protocol.get("detected"),
                **_mobile_budget_fields(b),
                "qualified_phone": bool(b.mobile),
                "phone_min_layers": per_phone_min if b.mobile else 0,
                "mobile_min_layer_share": share_fraction if b.mobile else 0.0,
                "mobile_min_layer_share_source": share_source if b.mobile else "",
                "mobile_max_layer_share": (
                    phone_caps.get(b.device_key, {}).get("share", 0.0)
                    if b.mobile
                    else 0.0
                ),
                "mobile_max_layer_share_source": (
                    phone_caps.get(b.device_key, {}).get("share_source", "")
                    if b.mobile
                    else ""
                ),
                "mobile_max_layers_share": (
                    phone_caps.get(b.device_key, {}).get("share_layers", 0)
                    if b.mobile
                    else 0
                ),
                "mobile_max_layers_fit": (
                    phone_caps.get(b.device_key, {}).get("fit_layers", 0)
                    if b.mobile
                    else 0
                ),
                "mobile_max_layers_effective": (
                    phone_caps.get(b.device_key, {}).get("effective_max_layers", 0)
                    if b.mobile
                    else 0
                ),
                "status": "Available",
                "lifecycle_stage": "Available",
                "participation": "Scheduled",
                "exclusion_reason": "",
                "predicted": True,
            }
        if b.mobile and b.memory_basis_source == "allocatable_mib" and b.memory_basis_mib is not None:
            assigned_row["allocatable_mib"] = b.memory_basis_mib
        assigned.append(assigned_row)

    # Devices not selected among eligible → excluded with reason
    selected_keys = {device_uid(d) for d in assigned}
    for b in eligible:
        if b.device_key not in selected_keys:
            protocol = dict(b.protocol or {})
            plan.excluded.append(
                {
                    "id": b.id,
                    "device_key": b.device_key,
                    "endpoint": b.endpoint,
                    "kind": b.kind,
                    "reason": "Not selected by scheduler for this mode",
                    "code": "not_selected",
                    "excluded_reason": "Not selected by scheduler for this mode",
                    "lifecycle_stage": "Available",
                    "mobile": bool(b.mobile),
                    "phone": bool(b.mobile),
                    "qualified": bool(b.qualified),
                    "protocol": protocol,
                    "protocol_status": protocol.get("status", "unknown"),
                    "rpc_protocol": protocol.get("detected"),
                    **_mobile_budget_fields(b),
                    "usable_mib": b.usable_mib,
                }
            )

    plan.ok = True
    plan.devices = assigned
    plan.tensor_split = ",".join(str(p) for p in split_parts)
    plan.estimated_time_ms = comp + rpc if math.isfinite(obj) else None
    plan.rpc_overhead_ms = rpc
    return plan


def with_shares(
    raw: list[dict],
    size_mib: float,
    phone_hosts: set[str] | None = None,
    *,
    n_layers: int | None = None,
    mode: ScheduleMode = "fastest",
    ctx: int = 2048,
    kv_mib: float | None = None,
    online_endpoints: set[str] | None = None,
    layer_ms_by_endpoint: dict[str, float] | None = None,
    rtt_by_endpoint: dict[str, float] | None = None,
    layer_ms_by_device: dict[str, float] | None = None,
    rtt_by_device: dict[str, float] | None = None,
    min_devices: int = 2,
    layer_sizes_mib: list[float] | None = None,
    require_phone_qualification: bool = False,
    expected_protocol: str | None = None,
) -> list[dict]:
    """Compatibility wrapper: place `size_mib` across online devices.

    Only online RPC workers are eligible. Raises InsufficientCapacity if the
    model cannot be placed under the chosen mode.
    """
    layers = n_layers
    if layers is None:
        # Heuristic block count when GGUF profile is unavailable.
        layers = max(1, int(round(size_mib / 80.0))) if size_mib > 0 else 1

    # If caller didn't pass online set, treat worker==down / online==False as offline;
    # devices without those flags stay eligible (RPC list implies they answered).
    plan = schedule_layers(
        raw,
        model_mib=size_mib,
        n_layers=layers,
        layer_sizes_mib=layer_sizes_mib,
        mode=mode,
        ctx=ctx,
        kv_mib=kv_mib,
        phone_hosts=phone_hosts,
        online_endpoints=online_endpoints,
        layer_ms_by_endpoint=layer_ms_by_endpoint,
        rtt_by_endpoint=rtt_by_endpoint,
        layer_ms_by_device=layer_ms_by_device,
        rtt_by_device=rtt_by_device,
        min_devices=min_devices,
        require_phone_qualification=require_phone_qualification,
        expected_protocol=expected_protocol,
    )
    if not plan.ok:
        raise InsufficientCapacity(plan.need_mib or size_mib, plan.have_mib, plan.error)
    return plan.devices


def list_devices() -> list[dict]:
    proc = ssh(f"{LLAMA_CLI} --rpc {RPC_ENDPOINTS} --list-devices", timeout=30)
    if proc.returncode != 0:
        raise SystemExit(proc.stderr or proc.stdout or "list-devices failed")
    raw = []
    for line in proc.stdout.splitlines():
        match = re.search(
            r"(RPC\d+):\s+(\S+)\s+\((\d+)\s+MiB,\s+(\d+)\s+MiB free\)",
            line,
        )
        if not match:
            continue
        raw.append(
            {
                "id": match.group(1),
                "endpoint": match.group(2),
                "total_mib": int(match.group(3)),
                "free_mib": int(match.group(4)),
            }
        )
    if not raw:
        raise SystemExit("no RPC devices")
    return raw


def model_mib() -> float:
    proc = ssh(f"stat -c %s {MODEL}", timeout=20)
    if proc.returncode != 0:
        raise SystemExit(proc.stderr or "could not stat the model")
    return int(proc.stdout.strip()) / (1024 * 1024)


def assign(devices: list[dict], size_mib: float) -> list[int]:
    """Legacy helper: proportional split by usable_mib (no GPU boost), capped."""
    weights = [max(0, int(d.get("weight") or d.get("usable_mib") or 0)) for d in devices]
    caps = [
        min(1.0, float(d["usable_mib"]) / size_mib) if size_mib > 0 else 1.0
        for d in devices
    ]
    total_w = sum(weights) or 1
    fractions = [w / total_w for w in weights]
    for _ in range(len(devices) + 1):
        excess = 0.0
        room = 0.0
        for i, fraction in enumerate(fractions):
            if fraction > caps[i] + 1e-9:
                excess += fraction - caps[i]
                fractions[i] = caps[i]
            elif fraction < caps[i] - 1e-9:
                room += weights[i]
        if excess <= 1e-6 or room <= 0:
            break
        for i, fraction in enumerate(fractions):
            if fraction < caps[i] - 1e-9:
                fractions[i] = fraction + excess * (weights[i] / room)
    scale = 1000
    parts = [max(0, round(fraction * scale)) for fraction in fractions]
    if sum(parts) == 0:
        parts = weights[:]
    for device, fraction, part in zip(devices, fractions, parts):
        device["share"] = fraction
        device["split"] = part
    return parts


def main() -> None:
    size = model_mib()
    try:
        devices = with_shares(list_devices(), size)
    except InsufficientCapacity as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1) from exc
    parts = [device["split"] for device in devices]
    print(f"model {size:.1f} MiB")
    for device in devices:
        print(
            f"{device.get('id',''):5} {device['kind']:11} {device.get('total_mib',0):5} MiB  "
            f"usable {device.get('usable_mib',0):.0f}  share {device['share'] * 100:5.1f}%  "
            f"layers {device.get('layers', '?')}  split {device['split']}"
        )
    split = ",".join(str(part) for part in parts)
    print(f"tensor-split {split}")
    if "--print" in sys.argv:
        return
    remote = (
        f"{LLAMA_CLI} -m {MODEL} --rpc {RPC_ENDPOINTS} -ngl 99 "
        f"--split-mode layer --tensor-split {split} -n 16 -c 64 "
        f'-p "Once upon a time" --single-turn --no-warmup --seed 1 --temp 0'
    )
    proc = ssh(remote, timeout=180)
    sys.stdout.write(proc.stdout)
    sys.stderr.write(proc.stderr)
    raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
