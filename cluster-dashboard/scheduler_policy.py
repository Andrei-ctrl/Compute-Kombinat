"""Pure policy helpers for adaptive scheduler decisions.

The live coordinator does not call these helpers yet.  They provide a small,
tested decision layer for Stage P3A so a future rebalance loop can account for
reload cost and measurement hysteresis without changing placement APIs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class RebalancePolicy:
    """Safety limits for changing a running placement."""

    cooldown_seconds: float = 300.0
    min_improvement: float = 0.15
    min_consecutive_samples: int = 3


@dataclass(frozen=True)
class RebalanceDecision:
    """Explainable result of a rebalance evaluation."""

    accepted: bool
    reason: str
    improvement: float = 0.0
    break_even_tokens: float = math.inf


def reload_break_even_tokens(
    reload_seconds: float,
    current_tok_per_second: float,
    candidate_tok_per_second: float,
) -> float:
    """Return output tokens needed to repay a placement reload.

    ``math.inf`` means the candidate is no faster or the inputs are invalid.
    A zero-second reload is immediately paid back when the candidate improves.
    """
    reload_s = float(reload_seconds)
    current = float(current_tok_per_second)
    candidate = float(candidate_tok_per_second)
    if reload_s < 0 or current <= 0 or candidate <= current:
        return math.inf
    gain_seconds_per_token = (1.0 / current) - (1.0 / candidate)
    if gain_seconds_per_token <= 0:
        return math.inf
    return reload_s / gain_seconds_per_token


def evaluate_rebalance(
    *,
    now_seconds: float,
    last_rebalance_seconds: float | None,
    current_tok_per_second: float,
    candidate_tok_per_second: float,
    reload_seconds: float,
    expected_session_tokens: float | None = None,
    consecutive_improvements: int = 0,
    policy: RebalancePolicy = RebalancePolicy(),
) -> RebalanceDecision:
    """Evaluate a candidate placement without changing live state.

    The decision is fail-closed.  Callers should supply fresh benchmark
    samples and invoke this function between requests.  ``expected_session``
    is optional because an interactive session may have no reliable length
    estimate.
    """
    current = float(current_tok_per_second)
    candidate = float(candidate_tok_per_second)
    improvement = (candidate / current) - 1.0 if current > 0 else 0.0
    break_even = reload_break_even_tokens(reload_seconds, current, candidate)

    if policy.cooldown_seconds < 0 or policy.min_improvement < 0:
        return RebalanceDecision(False, "invalid policy", improvement, break_even)
    if last_rebalance_seconds is not None:
        elapsed = float(now_seconds) - float(last_rebalance_seconds)
        if elapsed < policy.cooldown_seconds:
            return RebalanceDecision(False, "cooldown active", improvement, break_even)
    if current <= 0 or candidate <= current:
        return RebalanceDecision(False, "candidate is not faster", improvement, break_even)
    if improvement < policy.min_improvement:
        return RebalanceDecision(False, "improvement below threshold", improvement, break_even)
    if consecutive_improvements < policy.min_consecutive_samples:
        return RebalanceDecision(False, "insufficient confirming samples", improvement, break_even)
    if expected_session_tokens is not None and break_even > float(expected_session_tokens):
        return RebalanceDecision(False, "reload does not repay in session", improvement, break_even)
    return RebalanceDecision(True, "candidate accepted", improvement, break_even)

