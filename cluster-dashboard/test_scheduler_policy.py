import math
import unittest

from scheduler_policy import RebalancePolicy, evaluate_rebalance, reload_break_even_tokens


class SchedulerPolicyTests(unittest.TestCase):
    def test_break_even_uses_time_per_token(self):
        # 90 seconds to move from 1.58 to 2.0 tok/s.
        self.assertAlmostEqual(
            reload_break_even_tokens(90, 1.58, 2.0),
            677.142857,
            places=3,
        )

    def test_invalid_or_slower_candidate_never_rebalances(self):
        self.assertTrue(math.isinf(reload_break_even_tokens(90, 2.0, 1.0)))
        decision = evaluate_rebalance(
            now_seconds=1000,
            last_rebalance_seconds=None,
            current_tok_per_second=2.0,
            candidate_tok_per_second=1.9,
            reload_seconds=10,
            consecutive_improvements=5,
        )
        self.assertFalse(decision.accepted)
        self.assertEqual(decision.reason, "candidate is not faster")

    def test_hysteresis_requires_cooldown_threshold_and_samples(self):
        policy = RebalancePolicy(cooldown_seconds=300, min_improvement=0.15, min_consecutive_samples=3)
        kwargs = dict(
            now_seconds=100,
            last_rebalance_seconds=0,
            current_tok_per_second=2.0,
            candidate_tok_per_second=2.5,
            reload_seconds=10,
            consecutive_improvements=3,
            policy=policy,
        )
        self.assertEqual(evaluate_rebalance(**kwargs).reason, "cooldown active")
        kwargs["now_seconds"] = 301
        kwargs["consecutive_improvements"] = 2
        self.assertEqual(evaluate_rebalance(**kwargs).reason, "insufficient confirming samples")
        kwargs["consecutive_improvements"] = 3
        self.assertTrue(evaluate_rebalance(**kwargs).accepted)

    def test_session_length_can_reject_unpaid_reload(self):
        decision = evaluate_rebalance(
            now_seconds=1000,
            last_rebalance_seconds=None,
            current_tok_per_second=1.58,
            candidate_tok_per_second=2.0,
            reload_seconds=90,
            expected_session_tokens=500,
            consecutive_improvements=3,
        )
        self.assertFalse(decision.accepted)
        self.assertEqual(decision.reason, "reload does not repay in session")


if __name__ == "__main__":
    unittest.main()
