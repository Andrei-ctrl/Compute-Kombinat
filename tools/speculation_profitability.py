"""Offline profitability calculations for speculative decoding experiments."""

from __future__ import annotations

from dataclasses import dataclass


MIN_PILOT_GAIN = 0.05
MIN_CANDIDATE_GAIN = 0.15
MIN_PRIORITY_GAIN = 0.30


@dataclass(frozen=True)
class SpeculationResult:
    effective_tok_s: float
    baseline_tok_s: float
    speedup: float
    gain: float
    acceptance_rate: float
    average_accepted_tokens: float
    decision: str
    reason: str


def _positive(name: str, value: float) -> float:
    number = float(value)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def effective_throughput(
    *,
    accepted_tokens: float,
    cycles: int,
    draft_ms: float,
    verification_ms: float,
    communication_ms: float = 0.0,
    overhead_ms: float = 0.0,
) -> float:
    """Return committed tokens per second for a speculative cycle series."""
    if accepted_tokens <= 0 or cycles <= 0:
        raise ValueError("accepted_tokens and cycles must be positive")
    for name, value in (
        ("draft_ms", draft_ms),
        ("verification_ms", verification_ms),
    ):
        _positive(name, value)
    if communication_ms < 0 or overhead_ms < 0:
        raise ValueError("communication_ms and overhead_ms cannot be negative")
    cycle_ms = float(draft_ms) + float(verification_ms) + float(communication_ms) + float(overhead_ms)
    return float(accepted_tokens) / (int(cycles) * cycle_ms / 1000.0)


def assess_profitability(
    *,
    baseline_tok_s: float,
    accepted_tokens: float,
    cycles: int,
    draft_tokens: float,
    draft_ms: float,
    verification_ms: float,
    communication_ms: float = 0.0,
    overhead_ms: float = 0.0,
) -> SpeculationResult:
    """Classify a saved speculative run using explicit profitability gates."""
    baseline = _positive("baseline_tok_s", baseline_tok_s)
    if draft_tokens <= 0:
        raise ValueError("draft_tokens must be positive")
    if accepted_tokens > draft_tokens * cycles:
        raise ValueError("accepted_tokens exceeds drafted token count")
    throughput = effective_throughput(
        accepted_tokens=accepted_tokens,
        cycles=cycles,
        draft_ms=draft_ms,
        verification_ms=verification_ms,
        communication_ms=communication_ms,
        overhead_ms=overhead_ms,
    )
    speedup = throughput / baseline
    gain = speedup - 1.0
    acceptance_rate = float(accepted_tokens) / (float(draft_tokens) * int(cycles))
    average_accepted = float(accepted_tokens) / int(cycles)
    if gain < 0:
        decision, reason = "disable", "speculation is slower than baseline"
    elif gain < MIN_PILOT_GAIN:
        decision, reason = "disable", "gain is below the 5% pilot threshold"
    elif gain < MIN_CANDIDATE_GAIN:
        decision, reason = "pilot", "gain supports a controlled pilot"
    elif gain < MIN_PRIORITY_GAIN:
        decision, reason = "candidate", "gain supports comparison with the stable profile"
    else:
        decision, reason = "priority", "gain meets the priority adoption threshold"
    return SpeculationResult(
        effective_tok_s=round(throughput, 6),
        baseline_tok_s=round(baseline, 6),
        speedup=round(speedup, 6),
        gain=round(gain, 6),
        acceptance_rate=round(acceptance_rate, 6),
        average_accepted_tokens=round(average_accepted, 6),
        decision=decision,
        reason=reason,
    )
