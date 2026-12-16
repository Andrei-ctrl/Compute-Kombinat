#!/usr/bin/env python3
"""Per-device memory pool calculator for Stage E (30–32B) capacity checks.

Required memory =
  weights + KV + compute buffers + RPC overhead + OS reserve

CPU RAM and VRAM are separate pools. Unified mobile pools are counted once.
Verdicts are independent: can_load (fits) vs usable_speed (measured interactive
rate available). Never invents decode rates or fake measurements.

Imports layer_split reserves for consistency with the scheduler; does not load
GGUF files or download models.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

from layer_split import (
    COMPUTE_BUFFER_MIB,
    RPC_OVERHEAD_MIB,
    UNIFIED_KINDS,
    safety_margin_mib,
)

PoolKind = Literal["cpu_ram", "vram", "unified"]
SpeedVerdict = Literal["measured", "unknown", "insufficient"]

# Desktop / server OS headroom kept outside model allocation.
DEFAULT_OS_RESERVE_MIB = 1024.0
# Mobile unified pools already apply a large OS/system reserve elsewhere;
# still keep a small process floor so Required stays explicit.
MOBILE_OS_RESERVE_MIB = 256.0

# Reference sizes for Stage E planning (MiB). 14B is known from the live Q4_K_M
# file (~9 GiB). 32B Q4 is a placeholder band until a real GGUF is profiled —
# never treat the midpoint as a measured weight.
REF_14B_WEIGHT_MIB = 9.0 * 1024.0  # ~9 GiB known
REF_32B_WEIGHT_MIB_LOW = 18.0 * 1024.0
REF_32B_WEIGHT_MIB_HIGH = 22.0 * 1024.0
REF_32B_WEIGHT_MIB_PLACEHOLDER = 20.0 * 1024.0  # mid-band planning only

# Worked-example host: ~32 GiB combined system RAM + ~4 GiB VRAM.
EXAMPLE_COMBINED_RAM_MIB = 32.0 * 1024.0
EXAMPLE_VRAM_MIB = 4.0 * 1024.0


@dataclass(frozen=True)
class MemoryPool:
    """One physical memory pool on a host (CPU RAM, dedicated VRAM, or unified)."""

    name: str
    kind: PoolKind
    total_mib: float
    free_mib: float
    host: str = ""
    shared_group: str = ""
    device_id: str = ""

    def __post_init__(self) -> None:
        if self.kind not in {"cpu_ram", "vram", "unified"}:
            raise ValueError(f"invalid pool kind: {self.kind!r}")
        if self.total_mib < 0 or self.free_mib < 0:
            raise ValueError("pool totals/free must be >= 0")


@dataclass(frozen=True)
class RequirementBreakdown:
    """Explicit Required = weights + KV + compute + RPC + OS reserve."""

    weights_mib: float
    kv_mib: float
    compute_buffers_mib: float
    rpc_overhead_mib: float
    os_reserve_mib: float
    safety_reserve_mib: float = 0.0

    @property
    def total_mib(self) -> float:
        return (
            float(self.weights_mib)
            + float(self.kv_mib)
            + float(self.compute_buffers_mib)
            + float(self.rpc_overhead_mib)
            + float(self.os_reserve_mib)
            + float(self.safety_reserve_mib)
        )

    def as_dict(self) -> dict[str, float]:
        return {
            "weights_mib": round(float(self.weights_mib), 2),
            "kv_mib": round(float(self.kv_mib), 2),
            "compute_buffers_mib": round(float(self.compute_buffers_mib), 2),
            "rpc_overhead_mib": round(float(self.rpc_overhead_mib), 2),
            "os_reserve_mib": round(float(self.os_reserve_mib), 2),
            "safety_reserve_mib": round(float(self.safety_reserve_mib), 2),
            "required_mib": round(self.total_mib, 2),
        }


@dataclass
class PoolAccount:
    pool: MemoryPool
    os_reserve_mib: float
    safety_reserve_mib: float
    compute_buffers_mib: float
    rpc_overhead_mib: float
    allocatable_mib: float
    counted: bool = True
    skip_reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.pool.name,
            "kind": self.pool.kind,
            "host": self.pool.host,
            "shared_group": self.pool.shared_group or self.pool.name,
            "total_mib": round(float(self.pool.total_mib), 2),
            "free_mib": round(float(self.pool.free_mib), 2),
            "os_reserve_mib": round(float(self.os_reserve_mib), 2),
            "safety_reserve_mib": round(float(self.safety_reserve_mib), 2),
            "compute_buffers_mib": round(float(self.compute_buffers_mib), 2),
            "rpc_overhead_mib": round(float(self.rpc_overhead_mib), 2),
            "allocatable_mib": round(float(self.allocatable_mib), 2),
            "counted": self.counted,
            "skip_reason": self.skip_reason,
        }


@dataclass
class CapacityVerdict:
    """Separate load vs interactive-speed outcomes (INFERENCE_PLAN §5)."""

    can_load: bool
    usable_speed: bool
    speed_status: SpeedVerdict
    required: RequirementBreakdown
    ram_allocatable_mib: float
    vram_allocatable_mib: float
    unified_allocatable_mib: float
    combined_allocatable_mib: float
    headroom_mib: float
    pools: list[PoolAccount] = field(default_factory=list)
    measured_decode_tok_s: float | None = None
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "can_load": self.can_load,
            "usable_speed": self.usable_speed,
            "speed_status": self.speed_status,
            "required": self.required.as_dict(),
            "ram_allocatable_mib": round(self.ram_allocatable_mib, 2),
            "vram_allocatable_mib": round(self.vram_allocatable_mib, 2),
            "unified_allocatable_mib": round(self.unified_allocatable_mib, 2),
            "combined_allocatable_mib": round(self.combined_allocatable_mib, 2),
            "headroom_mib": round(self.headroom_mib, 2),
            "measured_decode_tok_s": self.measured_decode_tok_s,
            "pools": [p.as_dict() for p in self.pools],
            "notes": list(self.notes),
        }


def os_reserve_for_kind(kind: PoolKind) -> float:
    if kind == "unified":
        return float(MOBILE_OS_RESERVE_MIB)
    if kind == "vram":
        # Dedicated VRAM: OS reserve is on the host RAM side, not VRAM.
        return 0.0
    return float(DEFAULT_OS_RESERVE_MIB)


def safety_for_pool_kind(kind: PoolKind) -> float:
    """Map pool kinds onto layer_split safety margins."""
    if kind == "unified":
        return float(safety_margin_mib("phone"))
    if kind == "vram":
        return float(safety_margin_mib("gpu"))
    return float(safety_margin_mib("pc-cpu"))


def required_memory(
    weights_mib: float,
    *,
    kv_mib: float = 0.0,
    compute_buffers_mib: float = COMPUTE_BUFFER_MIB,
    rpc_overhead_mib: float = RPC_OVERHEAD_MIB,
    os_reserve_mib: float = DEFAULT_OS_RESERVE_MIB,
    safety_reserve_mib: float = 0.0,
    n_rpc_peers: int = 1,
) -> RequirementBreakdown:
    """Build Required for a placement.

    RPC overhead and compute buffers scale with peer count (one set per
    participating backend). OS / safety may be supplied as cluster totals.
    """
    peers = max(1, int(n_rpc_peers))
    return RequirementBreakdown(
        weights_mib=float(weights_mib),
        kv_mib=float(kv_mib),
        compute_buffers_mib=float(compute_buffers_mib) * peers,
        rpc_overhead_mib=float(rpc_overhead_mib) * peers,
        os_reserve_mib=float(os_reserve_mib),
        safety_reserve_mib=float(safety_reserve_mib),
    )


def _shared_key(pool: MemoryPool) -> str:
    if pool.shared_group:
        return pool.shared_group
    if pool.kind == "unified" and pool.host:
        return f"unified:{pool.host}"
    if pool.host and pool.device_id:
        return f"{pool.kind}:{pool.host}:{pool.device_id}"
    if pool.host:
        return f"{pool.kind}:{pool.host}:{pool.name}"
    return f"{pool.kind}:{pool.name}"


def account_pools(
    pools: Sequence[MemoryPool],
    *,
    compute_buffers_mib: float = COMPUTE_BUFFER_MIB,
    rpc_overhead_mib: float = RPC_OVERHEAD_MIB,
) -> list[PoolAccount]:
    """Per-pool allocatable budgets; unified groups counted once (max free)."""
    pool_list = list(pools)
    # For each unified shared_group, keep only the index with largest free.
    best_unified_idx: dict[str, int] = {}
    for i, pool in enumerate(pool_list):
        key = _shared_key(pool)
        if pool.kind != "unified" and not key.startswith("unified:"):
            continue
        prev = best_unified_idx.get(key)
        if prev is None or float(pool.free_mib) > float(pool_list[prev].free_mib):
            best_unified_idx[key] = i

    accounts: list[PoolAccount] = []
    for i, pool in enumerate(pool_list):
        os_r = os_reserve_for_kind(pool.kind)
        safety = safety_for_pool_kind(pool.kind)
        key = _shared_key(pool)
        is_unified = pool.kind == "unified" or key.startswith("unified:")
        counted = True
        skip_reason = ""
        if is_unified and best_unified_idx.get(key) != i:
            counted = False
            skip_reason = "shared_pool_already_counted"
            alloc = 0.0
        else:
            alloc = max(
                0.0,
                float(pool.free_mib)
                - os_r
                - safety
                - float(compute_buffers_mib)
                - float(rpc_overhead_mib),
            )

        accounts.append(
            PoolAccount(
                pool=pool,
                os_reserve_mib=os_r if counted else 0.0,
                safety_reserve_mib=safety if counted else 0.0,
                compute_buffers_mib=float(compute_buffers_mib) if counted else 0.0,
                rpc_overhead_mib=float(rpc_overhead_mib) if counted else 0.0,
                allocatable_mib=alloc if counted else 0.0,
                counted=counted,
                skip_reason=skip_reason,
            )
        )
    return accounts


def pool_totals(accounts: Sequence[PoolAccount]) -> dict[str, float]:
    ram = 0.0
    vram = 0.0
    unified = 0.0
    for row in accounts:
        if not row.counted:
            continue
        if row.pool.kind == "cpu_ram":
            ram += row.allocatable_mib
        elif row.pool.kind == "vram":
            vram += row.allocatable_mib
        else:
            unified += row.allocatable_mib
    return {
        "ram_allocatable_mib": ram,
        "vram_allocatable_mib": vram,
        "unified_allocatable_mib": unified,
        "combined_allocatable_mib": ram + vram + unified,
    }


def evaluate_capacity(
    pools: Sequence[MemoryPool],
    weights_mib: float,
    *,
    kv_mib: float = 0.0,
    compute_buffers_mib: float = COMPUTE_BUFFER_MIB,
    rpc_overhead_mib: float = RPC_OVERHEAD_MIB,
    measured_decode_tok_s: float | None = None,
    min_interactive_tok_s: float | None = None,
    notes: Sequence[str] | None = None,
) -> CapacityVerdict:
    """Decide can_load vs usable_speed for a set of physical pools.

    ``usable_speed`` is True only when a real measured decode rate exists and
    (optionally) meets ``min_interactive_tok_s``. Missing measurements →
    usable_speed False with speed_status \"unknown\" — never invented.
    """
    accounts = account_pools(
        pools,
        compute_buffers_mib=compute_buffers_mib,
        rpc_overhead_mib=rpc_overhead_mib,
    )
    counted = [a for a in accounts if a.counted]
    n_peers = max(1, len(counted))
    # OS + safety are already subtracted per pool; Required for the model
    # side is weights + KV + peer-scaled buffers/RPC (pool-side already paid).
    # Report the full formula including OS/safety totals for transparency.
    os_total = sum(a.os_reserve_mib for a in counted)
    safety_total = sum(a.safety_reserve_mib for a in counted)
    required = required_memory(
        weights_mib,
        kv_mib=kv_mib,
        compute_buffers_mib=compute_buffers_mib,
        rpc_overhead_mib=rpc_overhead_mib,
        os_reserve_mib=os_total,
        safety_reserve_mib=safety_total,
        n_rpc_peers=n_peers,
    )
    totals = pool_totals(accounts)
    # Allocatable already net of per-pool OS/safety/buffers/RPC; compare
    # weights+KV against that net capacity.
    need_weights_kv = float(weights_mib) + float(kv_mib)
    have = totals["combined_allocatable_mib"]
    can_load = have + 1e-6 >= need_weights_kv
    headroom = have - need_weights_kv

    speed_notes: list[str] = list(notes or ())
    if measured_decode_tok_s is None:
        usable_speed = False
        speed_status: SpeedVerdict = "unknown"
        speed_notes.append("usable_speed unknown: no measured decode_tok_s")
    elif min_interactive_tok_s is not None and float(measured_decode_tok_s) < float(min_interactive_tok_s):
        usable_speed = False
        speed_status = "insufficient"
        speed_notes.append(
            f"measured decode {measured_decode_tok_s} tok/s below min {min_interactive_tok_s}"
        )
    else:
        usable_speed = True
        speed_status = "measured"

    if not can_load:
        speed_notes.append(
            f"can_load false: need weights+KV {need_weights_kv:.1f} MiB, "
            f"have allocatable {have:.1f} MiB"
        )

    return CapacityVerdict(
        can_load=can_load,
        usable_speed=usable_speed,
        speed_status=speed_status,
        required=required,
        ram_allocatable_mib=totals["ram_allocatable_mib"],
        vram_allocatable_mib=totals["vram_allocatable_mib"],
        unified_allocatable_mib=totals["unified_allocatable_mib"],
        combined_allocatable_mib=have,
        headroom_mib=headroom,
        pools=accounts,
        measured_decode_tok_s=measured_decode_tok_s,
        notes=speed_notes,
    )


def pools_from_rpc_devices(
    devices: Sequence[dict[str, Any]],
    *,
    phone_hosts: set[str] | None = None,
) -> list[MemoryPool]:
    """Map RPC --list-devices rows into MemoryPool objects.

    GPU-sized heaps (< 8 GiB total) → vram; phone hosts → unified; else cpu_ram.
    """
    phones = {h for h in (phone_hosts or set()) if h}
    out: list[MemoryPool] = []
    for i, dev in enumerate(devices):
        endpoint = str(dev.get("endpoint") or "")
        host = endpoint.rsplit(":", 1)[0] if endpoint else str(dev.get("host") or "")
        total = float(dev.get("total_mib") or 0)
        free = float(dev.get("free_mib") or 0)
        rid = str(dev.get("id") or f"dev{i}")
        kind_hint = str(dev.get("pool_kind") or "").lower()
        if kind_hint in {"cpu_ram", "vram", "unified"}:
            kind: PoolKind = kind_hint  # type: ignore[assignment]
        elif host in phones or str(dev.get("kind") or "") in UNIFIED_KINDS:
            kind = "unified"
        elif 0 < total < 8000:
            kind = "vram"
        else:
            kind = "cpu_ram"
        shared = ""
        if kind == "unified" and host:
            shared = f"unified:{host}"
        out.append(
            MemoryPool(
                name=f"{host or 'host'}:{rid}",
                kind=kind,
                total_mib=total,
                free_mib=free,
                host=host,
                shared_group=shared,
                device_id=rid,
            )
        )
    return out


def example_cluster_pools(
    *,
    ram_mib: float = EXAMPLE_COMBINED_RAM_MIB,
    vram_mib: float = EXAMPLE_VRAM_MIB,
    ram_free_mib: float | None = None,
    vram_free_mib: float | None = None,
) -> list[MemoryPool]:
    """~32 GiB combined RAM + ~4 GiB VRAM worked-example topology."""
    return [
        MemoryPool(
            name="pc+server-ram",
            kind="cpu_ram",
            total_mib=float(ram_mib),
            free_mib=float(ram_mib if ram_free_mib is None else ram_free_mib),
            host="core",
            device_id="ram",
        ),
        MemoryPool(
            name="pc-vram",
            kind="vram",
            total_mib=float(vram_mib),
            free_mib=float(vram_mib if vram_free_mib is None else vram_free_mib),
            host="pc",
            device_id="gpu0",
        ),
    ]


def worked_examples(*, kv_mib: float = 512.0) -> dict[str, Any]:
    """Documented Stage E numbers: 14B known (~9 GiB) and 32B Q4 placeholder.

    Against ~32 GiB combined RAM + ~4 GiB VRAM. Reports can_load separately
    from usable_speed (speed stays unknown without measurements).
    """
    pools = example_cluster_pools()
    ex_14 = evaluate_capacity(pools, REF_14B_WEIGHT_MIB, kv_mib=kv_mib)
    ex_32_mid = evaluate_capacity(pools, REF_32B_WEIGHT_MIB_PLACEHOLDER, kv_mib=kv_mib)
    ex_32_low = evaluate_capacity(pools, REF_32B_WEIGHT_MIB_LOW, kv_mib=kv_mib)
    ex_32_high = evaluate_capacity(pools, REF_32B_WEIGHT_MIB_HIGH, kv_mib=kv_mib)
    return {
        "cluster": {
            "combined_ram_mib": EXAMPLE_COMBINED_RAM_MIB,
            "vram_mib": EXAMPLE_VRAM_MIB,
            "kv_mib": kv_mib,
            "note": "Planning snapshot only; not a live probe",
        },
        "qwen25_14b_q4_k_m": {
            "weight_mib": REF_14B_WEIGHT_MIB,
            "weight_source": "known_approx_9_gib",
            "verdict": ex_14.as_dict(),
        },
        "qwen25_32b_q4_placeholder": {
            "weight_mib_low": REF_32B_WEIGHT_MIB_LOW,
            "weight_mib_high": REF_32B_WEIGHT_MIB_HIGH,
            "weight_mib_mid": REF_32B_WEIGHT_MIB_PLACEHOLDER,
            "weight_source": "placeholder_18_22_gib_not_measured",
            "verdict_mid": ex_32_mid.as_dict(),
            "verdict_low": ex_32_low.as_dict(),
            "verdict_high": ex_32_high.as_dict(),
        },
    }
