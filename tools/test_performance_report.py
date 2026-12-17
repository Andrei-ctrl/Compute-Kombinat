import sys
import unittest
from datetime import datetime, timezone

sys.path.insert(0, str(__file__).replace("\\", "/").rsplit("/", 1)[0])
import performance_report


NOW = datetime(2026, 12, 17, 12, tzinfo=timezone.utc)


def record(config, *, created_at="2026-12-17T11:00:00+00:00", decode=2.0, e2e=10.0, verification="runtime_verified", errors=None):
    return {
        "config": config,
        "created_at": created_at,
        "decode_tok_s": decode,
        "e2e_s": e2e,
        "placement_verification": verification,
        "errors": errors,
        "identity": {"model_hash": "model-a", "ctx": 2048, "runtime": "llama.cpp"},
    }


class PerformanceReportTests(unittest.TestCase):
    def test_rankings_are_median_and_speedup_is_deterministic(self):
        result = performance_report.build_report(
            [record("slow", e2e=10), record("slow", e2e=12), record("fast", e2e=5)],
            now=NOW,
            baseline="slow",
        )
        self.assertEqual([row["config"] for row in result["rankings"]], ["fast", "slow"])
        self.assertEqual(result["rankings"][0]["median_e2e_s"], 5.0)
        self.assertEqual(result["rankings"][0]["speedup_vs_baseline"], 2.2)

    def test_stale_and_future_records_are_rejected(self):
        result = performance_report.build_report(
            [record("old", created_at="2026-12-15T11:00:00+00:00"), record("future", created_at="2026-12-18T11:00:00+00:00")],
            now=NOW,
            max_age_hours=24,
        )
        self.assertEqual(result["accepted_records"], 0)
        self.assertEqual({row["config"] for row in result["rejected_records"]}, {"old", "future"})

    def test_unverified_and_error_records_are_rejected(self):
        result = performance_report.build_report(
            [record("launch", verification="launch_verified"), record("error", errors=["timeout"])],
            now=NOW,
        )
        self.assertEqual(result["accepted_records"], 0)
        reasons = {row["config"]: row["reasons"] for row in result["rejected_records"]}
        self.assertIn("placement_not_runtime_verified", reasons["launch"])
        self.assertIn("measurement_errors", reasons["error"])

    def test_incomplete_identity_is_rejected(self):
        item = record("missing")
        item["identity"] = {"model_hash": "model-a"}
        result = performance_report.build_report([item], now=NOW)
        self.assertIn("incomplete_identity", result["rejected_records"][0]["reasons"])


if __name__ == "__main__":
    unittest.main()
