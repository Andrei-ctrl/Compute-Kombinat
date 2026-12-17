import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from speculation_profitability import assess_profitability, effective_throughput


class SpeculationProfitabilityTests(unittest.TestCase):
    def test_effective_throughput_includes_all_cycle_costs(self):
        # 12 committed tokens over 3 cycles at 100 ms each = 40 tok/s.
        self.assertEqual(
            effective_throughput(
                accepted_tokens=12,
                cycles=3,
                draft_ms=40,
                verification_ms=50,
                communication_ms=5,
                overhead_ms=5,
            ),
            40.0,
        )

    def test_negative_or_small_gain_disables(self):
        result = assess_profitability(
            baseline_tok_s=10,
            accepted_tokens=3,
            cycles=1,
            draft_tokens=4,
            draft_ms=100,
            verification_ms=250,
        )
        self.assertEqual(result.decision, "disable")
        self.assertLess(result.gain, 0)

    def test_acceptance_rate_and_candidate_gate(self):
        result = assess_profitability(
            baseline_tok_s=10,
            accepted_tokens=18,
            cycles=3,
            draft_tokens=8,
            draft_ms=200,
            verification_ms=300,
        )
        self.assertAlmostEqual(result.acceptance_rate, 0.75)
        self.assertEqual(result.decision, "candidate")
        self.assertGreaterEqual(result.gain, 0.15)

    def test_excess_acceptance_and_invalid_inputs_fail(self):
        with self.assertRaises(ValueError):
            assess_profitability(
                baseline_tok_s=10,
                accepted_tokens=9,
                cycles=1,
                draft_tokens=8,
                draft_ms=1,
                verification_ms=1,
            )
        with self.assertRaises(ValueError):
            effective_throughput(
                accepted_tokens=1,
                cycles=1,
                draft_ms=0,
                verification_ms=1,
            )


if __name__ == "__main__":
    unittest.main()
