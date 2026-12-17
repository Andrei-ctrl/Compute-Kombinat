"""Pure role assignment for adaptive inference planning.

This module consumes a measured device snapshot and returns an explainable
candidate assignment. It never probes devices, starts workers, or changes a
running deployment. Placement of target layers remains the responsibility of
``layer_split.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Iterable


@dataclass(frozen=True)
class RoleCandidate:
    """Measured capabilities and current resource state for one backend."""

    device_id: str
    roles: frozenset[str]
    available_mib: float
    target_tok_per_second: float = 0.0
    draft_tok_per_second: float = 0.0
    coordinator_rtt_ms: float = 0.0
    cpu_load: float = 0.0
    reliability: float = 1.0


@dataclass(frozen=True)
class RoleAssignment:
    """Explainable result of a role assignment calculation."""

    coordinator: str | None
    target_workers: tuple[str, ...]
    draft_worker: str | None
    standby_workers: tuple[str, ...]
    rejected: dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "coordinator": self.coordinator,
            "target_workers": list(self.target_workers),
            "draft_worker": self.draft_worker,
            "standby_workers": list(self.standby_workers),
            "rejected": dict(self.rejected),
        }


def _valid(candidate: RoleCandidate, required_mib: float) -> bool:
    return (
        math.isfinite(float(candidate.available_mib))
        and math.isfinite(float(candidate.reliability))
        and candidate.available_mib >= required_mib
        and candidate.reliability > 0
    )


def _coordinator_score(candidate: RoleCandidate) -> tuple[float, str]:
    # Lower RTT and load are better. Reliability is deliberately dominant.
    score = (
        candidate.reliability * 100.0
        - max(0.0, candidate.coordinator_rtt_ms)
        - max(0.0, candidate.cpu_load) * 0.2
    )
    return score, candidate.device_id


def _target_score(candidate: RoleCandidate) -> tuple[float, str]:
    score = candidate.target_tok_per_second * max(0.0, candidate.reliability)
    score -= max(0.0, candidate.cpu_load) * 0.01
    return score, candidate.device_id


def _draft_score(candidate: RoleCandidate) -> tuple[float, str]:
    score = candidate.draft_tok_per_second * max(0.0, candidate.reliability)
    score -= max(0.0, candidate.coordinator_rtt_ms) * 0.02
    return score, candidate.device_id


def assign_roles(
    candidates: Iterable[RoleCandidate],
    *,
    coordinator_required_mib: float = 256.0,
    target_required_mib: float = 0.0,
    draft_required_mib: float = 0.0,
    require_draft: bool = False,
    allow_hybrid: bool = False,
    min_draft_speed_ratio: float = 0.0,
    target_baseline_tok_per_second: float = 0.0,
) -> RoleAssignment:
    """Rank measured candidates and assign coordinator, target, draft, standby.

    A candidate can be used for multiple roles only when ``allow_hybrid`` is
    enabled and the candidate explicitly advertises ``hybrid``. Memory
    requirements are checked independently for each role.
    """
    rows = list(candidates)
    by_id = {row.device_id: row for row in rows if row.device_id}
    rejected: dict[str, str] = {}
    if len(by_id) != len(rows):
        for row in rows:
            if not row.device_id:
                rejected["<empty>"] = "missing device id"

    coordinator_pool = [
        row for row in by_id.values()
        if "coordinator" in row.roles or (allow_hybrid and "hybrid" in row.roles)
    ]
    coordinator_pool = [row for row in coordinator_pool if _valid(row, coordinator_required_mib)]
    coordinator = max(coordinator_pool, key=_coordinator_score, default=None)
    if coordinator is None:
        rejected["coordinator"] = "no candidate satisfies role and memory requirements"

    target_pool = [
        row for row in by_id.values()
        if "target" in row.roles or (allow_hybrid and "hybrid" in row.roles)
    ]
    if not allow_hybrid and coordinator is not None:
        target_pool = [row for row in target_pool if row.device_id != coordinator.device_id]
    target_pool = [row for row in target_pool if _valid(row, target_required_mib)]
    target_pool.sort(key=_target_score, reverse=True)
    target_workers = [row.device_id for row in target_pool]
    if not target_workers:
        rejected["target"] = "no candidate satisfies role and memory requirements"

    draft_pool = [
        row for row in by_id.values()
        if "draft" in row.roles or (allow_hybrid and "hybrid" in row.roles)
    ]
    if not allow_hybrid:
        excluded = {row.device_id for row in target_pool}
        if coordinator is not None:
            excluded.add(coordinator.device_id)
        draft_pool = [row for row in draft_pool if row.device_id not in excluded]
    draft_pool = [row for row in draft_pool if _valid(row, draft_required_mib)]
    if min_draft_speed_ratio > 0 and target_baseline_tok_per_second > 0:
        threshold = target_baseline_tok_per_second * min_draft_speed_ratio
        draft_pool = [row for row in draft_pool if row.draft_tok_per_second >= threshold]
    draft = max(draft_pool, key=_draft_score, default=None)
    if require_draft and draft is None:
        rejected["draft"] = "no candidate passes draft speed and memory requirements"

    used = set(target_workers)
    if coordinator is not None:
        used.add(coordinator.device_id)
    if draft is not None:
        used.add(draft.device_id)
    if not allow_hybrid and coordinator is not None and draft is not None and coordinator.device_id == draft.device_id:
        draft = None
        rejected["draft"] = "coordinator cannot also be draft without hybrid role"
        used.discard(coordinator.device_id)
        used.add(coordinator.device_id)
    standby = tuple(row.device_id for row in by_id.values() if row.device_id not in used)
    return RoleAssignment(
        coordinator=coordinator.device_id if coordinator else None,
        target_workers=tuple(target_workers),
        draft_worker=draft.device_id if draft else None,
        standby_workers=standby,
        rejected=rejected,
    )

