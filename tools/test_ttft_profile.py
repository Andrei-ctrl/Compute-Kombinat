import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from ttft_profile import parse_lengths, prompt_for_tokens, run_profile, summarize


class TtftProfileTests(unittest.TestCase):
    def test_prompt_lengths_are_deterministic_and_nonempty(self):
        self.assertEqual(prompt_for_tokens(16), prompt_for_tokens(16))
        self.assertGreater(len(prompt_for_tokens(1024)), len(prompt_for_tokens(16)))

    def test_parse_lengths_rejects_invalid_values(self):
        self.assertEqual(parse_lengths("16, 64"), [16, 64])
        with self.assertRaises(ValueError):
            parse_lengths("16,0")

    def test_default_run_is_offline_plan(self):
        result = run_profile(
            base_url="http://127.0.0.1:8080", lengths=[16, 64], repeats=2,
            max_tokens=8, live=False
        )
        self.assertEqual(result["rows"], [])
        self.assertFalse(result["plan"]["live"])

    def test_summary_uses_median_and_actual_prompt_tokens(self):
        result = {
            "rows": [
                {"target_prompt_tokens": 16, "ok": True, "ttft_ms": 100, "prompt_ms": 80, "prompt_tokens": 15},
                {"target_prompt_tokens": 16, "ok": True, "ttft_ms": 300, "prompt_ms": 120, "prompt_tokens": 17},
                {"target_prompt_tokens": 16, "ok": False, "ttft_ms": 1, "prompt_ms": 1, "prompt_tokens": 16},
            ]
        }
        summary = summarize(result)["summary"][0]
        self.assertEqual(summary["ttft_ms_median"], 200)
        self.assertEqual(summary["prompt_ms_median"], 100)
        self.assertEqual(summary["actual_prompt_tokens"], [15, 17])


if __name__ == "__main__":
    unittest.main()
