"""Mocked tests for the explicit Stage A+ integration smoke mode."""

from __future__ import annotations

import json
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from typing import Any
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import stage_a_plus_sustained as runner  # noqa: E402


def dashboard_snapshot() -> dict:
    rpc = [endpoint.strip() for endpoint in runner.EXPECTED_RPC.split(",")]
    devices = [device.strip() for device in runner.EXPECTED_DEVICE.split(",")]
    return {
        "llama": {
            "pid": 4821,
            "running": True,
            "ready": True,
            "healthy": True,
            "model": "expected-model.gguf",
            "rpc": runner.EXPECTED_RPC,
            "placement": {
                "predicted_devices": [{"id": device} for device in devices],
            },
            "actual_allocation": {
                "devices": [{"id": device} for device in devices],
            },
            "placement_match": True,
            "placement_verification": "runtime_verified",
        },
        "workers_status": [
            {"endpoint": endpoint, "state": "READY"} for endpoint in rpc
        ],
    }


class IncrementingClock:
    def __init__(self, step: float = 0.001) -> None:
        self.now = 0.0
        self.step = step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


class SequenceClock:
    def __init__(self, *values: float) -> None:
        self.values = iter(values)
        self.last = 0.0

    def __call__(self) -> float:
        self.last = next(self.values, self.last)
        return self.last


class SustainedClock:
    def __init__(self, elapsed: float) -> None:
        self.values = iter((0.0, 0.0, 0.0, 0.0, elapsed, elapsed))
        self.last = elapsed

    def __call__(self) -> float:
        self.last = next(self.values, self.last)
        return self.last


def sustained_dashboard_snapshot() -> dict:
    rpc = [endpoint.strip() for endpoint in runner.EXPECTED_RPC.split(",")]
    devices = [device.strip() for device in runner.EXPECTED_DEVICE.split(",")]
    return {
        "llama": {
            "pid": 4821,
            "running": True,
            "ready": True,
            "healthy": True,
            "model": "expected-model.gguf",
            "rpc": runner.EXPECTED_RPC,
            "placement": {
                "predicted_devices": [{"id": device} for device in devices],
            },
            "actual_allocation": {
                "devices": [{"id": device} for device in devices],
            },
            "placement_match": True,
            "placement_verification": "runtime_verified",
        },
        "workers_status": [
            {"endpoint": endpoint, "state": "READY"} for endpoint in rpc
        ],
    }


class StageAPlusSmokeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.out_dir = Path(__file__).resolve().parent / ".stage_a_plus_smoke_test_output"
        self.out_dir.mkdir(exist_ok=True)
        self.addCleanup(self._clean_reports)

    def _clean_reports(self) -> None:
        for path in self.out_dir.glob("stage_a_plus_smoke_*.json"):
            path.unlink()
        for path in self.out_dir.glob("stage_a_plus_smoke_*.md"):
            path.unlink()
        try:
            self.out_dir.rmdir()
        except OSError:
            pass

    def _run(
        self,
        snapshots: list[object],
        completion: dict,
        *,
        clock_step: float = 0.001,
        clock_values: tuple[float, ...] | None = None,
        timeouts: list[float] | None = None,
    ) -> tuple[int, dict]:
        args = runner.parse_args(
            ["--smoke", "--allow-live-inference", "--out-dir", str(self.out_dir)]
        )
        with (
            patch.object(runner, "health", return_value=(True, "ok")),
            patch.object(runner, "fetch_dashboard_state", side_effect=iter(snapshots)),
            patch.object(
                runner,
                "verify_skip_load_identity",
                return_value=(True, [], {"expected": {}, "actual": {}}),
            ),
            patch.object(runner, "chat_completion", return_value=completion) as chat_mock,
            patch.object(
                runner.time,
                "perf_counter",
                side_effect=(
                    SequenceClock(*clock_values)
                    if clock_values is not None
                    else IncrementingClock(clock_step)
                ),
            ),
        ):
            rc = runner.run_smoke(args)
            if timeouts is not None:
                timeouts.extend(
                    call.kwargs["timeout"] for call in chat_mock.call_args_list
                )
        report_path = next(self.out_dir.glob("stage_a_plus_smoke_*.json"))
        return rc, json.loads(report_path.read_text(encoding="utf-8"))

    def test_requires_explicit_live_inference_opt_in(self) -> None:
        with self.assertRaises(SystemExit) as raised:
            runner.parse_args(["--smoke"])
        self.assertEqual(raised.exception.code, 2)

    def test_smoke_dry_run_needs_no_live_inference_opt_in(self) -> None:
        output = StringIO()
        with (
            patch.object(runner, "health") as health,
            patch.object(runner, "fetch_dashboard_state") as fetch_state,
            patch.object(runner, "chat_completion") as completion,
            redirect_stdout(output),
        ):
            rc = runner.main(["--smoke", "--dry-run"])

        self.assertEqual(rc, 0)
        self.assertIn("dry-run only; no live inference executed", output.getvalue())
        health.assert_not_called()
        fetch_state.assert_not_called()
        completion.assert_not_called()

    def test_coordinator_status_mismatch_fails_and_persists(self) -> None:
        state = dashboard_snapshot()
        state["llama"]["pid"] = None
        rc, report = self._run(
            [state, dashboard_snapshot()],
            {"ok": True},
        )

        self.assertEqual(rc, 2)
        self.assertEqual(report["verdict"], "SMOKE_FAILED")
        self.assertEqual(report["duration_s"], 0.0)
        self.assertFalse(report["checks"]["coordinator_status_start_end"])
        self.assertTrue(any("real coordinator PID" in reason for reason in report["failure_reasons"]))

    def test_stream_failure_fails_without_sustained_pass(self) -> None:
        rc, report = self._run(
            [dashboard_snapshot(), dashboard_snapshot()],
            {"ok": False, "error": "stream disconnected"},
        )

        self.assertEqual(rc, 2)
        self.assertEqual(report["verdict"], "SMOKE_FAILED")
        self.assertFalse(report["checks"]["streamed_completions"])
        self.assertFalse(report["sustained_qualification_pass"])
        self.assertTrue(any("streamed completion" in reason for reason in report["failure_reasons"]))

    def test_mid_run_status_failure_records_early_stop_and_short_duration(self) -> None:
        failed_mid = dashboard_snapshot()
        failed_mid["workers_status"][0]["state"] = "FAILED"
        rc, report = self._run(
            [dashboard_snapshot(), failed_mid, dashboard_snapshot()],
            {"ok": True, "completion_tokens": 20},
        )

        self.assertEqual(rc, 2)
        self.assertEqual(report["verdict"], "SMOKE_FAILED")
        self.assertFalse(report["checks"]["duration_reached"])
        self.assertLess(report["duration_s"], runner.SMOKE_DURATION_SECONDS)
        self.assertTrue(any("not active" in reason for reason in report["failure_reasons"]))

    def test_healthy_smoke_has_distinct_report_and_nonqualification_verdict(self) -> None:
        rc, report = self._run(
            [dashboard_snapshot(), dashboard_snapshot(), dashboard_snapshot()],
            {"ok": True, "completion_tokens": 20, "decode_tok_s": 2.0},
            clock_step=61.0,
        )
        markdown = next(self.out_dir.glob("stage_a_plus_smoke_*.md")).read_text(
            encoding="utf-8"
        )

        self.assertEqual(rc, 0)
        self.assertEqual(report["mode"], "integration_smoke")
        self.assertEqual(report["target_duration_s"], 120.0)
        self.assertEqual(report["verdict"], "SMOKE_HEALTHY")
        self.assertFalse(report["sustained_qualification_pass"])
        self.assertIn("not a 30-minute soak", markdown)
        self.assertIn("Sustained qualification: NOT EVALUATED", markdown)

    def test_final_completion_timeout_is_clamped_to_remaining_deadline(self) -> None:
        timeouts: list[float] = []
        rc, report = self._run(
            [dashboard_snapshot(), dashboard_snapshot(), dashboard_snapshot()],
            {"ok": True, "completion_tokens": 20},
            clock_values=(0.0, 119.5, 120.1, 120.1),
            timeouts=timeouts,
        )

        self.assertEqual(rc, 0)
        self.assertEqual(len(timeouts), 2)
        self.assertEqual(timeouts[-1], 0.5)
        self.assertLess(timeouts[-1], runner.SMOKE_COMPLETION_TIMEOUT_SECONDS)
        self.assertTrue(report["checks"]["duration_reached"])


class StageAPlusSustainedTests(unittest.TestCase):
    def setUp(self) -> None:
        self.out_dir = Path(__file__).resolve().parent / ".stage_a_plus_sustained_test_output"
        self.out_dir.mkdir(exist_ok=True)
        self.addCleanup(self._clean_reports)

    def _clean_reports(self) -> None:
        for path in self.out_dir.glob("stage_a_plus_sustained_*.json"):
            path.unlink()
        for path in self.out_dir.glob("stage_a_plus_sustained_*.md"):
            path.unlink()
        try:
            self.out_dir.rmdir()
        except OSError:
            pass

    def _run(
        self,
        snapshots: list[dict],
        *,
        elapsed: float = 1800.0,
        completion: dict | None = None,
        degradation: dict | None = None,
        identity_results: list[Any] | None = None,
    ) -> tuple[int, dict]:
        args = runner.parse_args(
            ["--minutes", "30", "--out-dir", str(self.out_dir)]
        )
        successful_completion = {
            "ok": True,
            "elapsed_s": 1.0,
            "completion_tokens": 20,
            "decode_tok_s": 2.0,
            "wall_tok_s": 2.0,
            "ttft_ms": 5.0,
            "truncated": False,
            "empty_content": False,
        }
        successful_degradation = {
            "first_n": 1,
            "last_n": 1,
            "first_median": 2.0,
            "last_median": 1.9,
            "exceeds_threshold": False,
            "drop_pct": 5.0,
        }
        identities = identity_results or [
            (True, [], {"expected": {}, "actual": {}})
        ]
        identity_iter = iter(identities)

        def verify_identity(state: dict) -> Any:
            result = next(identity_iter, identities[-1])
            if isinstance(result, Exception):
                raise result
            return result

        with (
            patch.object(runner, "health", return_value=(True, "ok")),
            patch.object(runner, "fetch_dashboard_state", side_effect=snapshots),
            patch.object(
                runner,
                "verify_skip_load_identity",
                side_effect=verify_identity,
            ),
            patch.object(
                runner,
                "chat_completion",
                side_effect=[
                    {"ok": True, "completion_tokens": 8},
                    completion or successful_completion,
                ],
            ),
            patch.object(
                runner,
                "decode_drop_first_vs_last",
                return_value=degradation or successful_degradation,
            ),
            patch.object(runner, "build_artifact_meta", return_value={}),
            patch.object(runner.time, "perf_counter", side_effect=SustainedClock(elapsed)),
        ):
            rc = runner.main(
                ["--minutes", "30", "--out-dir", str(self.out_dir)]
            )
        report_path = next(self.out_dir.glob("stage_a_plus_sustained_*.json"))
        return rc, json.loads(report_path.read_text(encoding="utf-8"))

    def test_pass_requires_exact_duration_and_all_required_observations(self) -> None:
        snapshot = sustained_dashboard_snapshot()
        rc, report = self._run([snapshot, snapshot, snapshot])

        self.assertEqual(rc, 0)
        self.assertEqual(report["verdict"], "PASS")
        self.assertTrue(report["checks"]["duration_reached"])
        self.assertTrue(report["checks"]["dashboard_status_available"])
        self.assertTrue(report["checks"]["identity_stable"])
        self.assertTrue(report["checks"]["actual_placement_verified"])

    def test_95_percent_duration_with_missing_status_is_inconclusive(self) -> None:
        start = sustained_dashboard_snapshot()
        mid = sustained_dashboard_snapshot()
        del mid["llama"]["actual_allocation"]
        end = sustained_dashboard_snapshot()
        rc, report = self._run([start, mid, end], elapsed=1710.0)

        self.assertEqual(rc, 2)
        self.assertEqual(report["verdict"], "INCONCLUSIVE")
        self.assertFalse(report["duration_reached"])
        self.assertIsNone(report["checks"]["duration_reached"])

    def test_missing_degradation_windows_are_inconclusive(self) -> None:
        snapshot = sustained_dashboard_snapshot()
        rc, report = self._run(
            [snapshot, snapshot, snapshot],
            degradation={
                "first_n": 0,
                "last_n": 0,
                "first_median": None,
                "last_median": None,
                "exceeds_threshold": None,
            },
        )

        self.assertEqual(rc, 2)
        self.assertEqual(report["verdict"], "INCONCLUSIVE")
        self.assertIsNone(report["checks"]["decode_drop_ok"])

    def test_observed_decode_degradation_fails(self) -> None:
        snapshot = sustained_dashboard_snapshot()
        rc, report = self._run(
            [snapshot, snapshot, snapshot],
            degradation={
                "first_n": 3,
                "last_n": 3,
                "first_median": 10.0,
                "last_median": 8.0,
                "exceeds_threshold": True,
                "drop_pct": 20.0,
            },
        )

        self.assertEqual(rc, 2)
        self.assertEqual(report["verdict"], "FAIL")
        self.assertFalse(report["checks"]["decode_drop_ok"])

    def test_missing_coordinator_pid_is_inconclusive(self) -> None:
        snapshot = sustained_dashboard_snapshot()
        snapshot["llama"]["pid"] = None
        rc, report = self._run([snapshot, snapshot])

        self.assertEqual(rc, 2)
        self.assertEqual(report["verdict"], "INCONCLUSIVE")

    def test_dashboard_unavailable_during_preflight_is_inconclusive(self) -> None:
        unavailable = runner.DashboardStatusError("dashboard unavailable")
        rc, report = self._run([unavailable, unavailable])

        self.assertEqual(rc, 2)
        self.assertEqual(report["verdict"], "INCONCLUSIVE")
        self.assertFalse(report["failure_reasons"])
        self.assertTrue(report["inconclusive_reasons"])

    def test_malformed_or_missing_initial_status_is_inconclusive(self) -> None:
        rc, report = self._run([{}, {}])

        self.assertEqual(rc, 2)
        self.assertEqual(report["verdict"], "INCONCLUSIVE")
        self.assertFalse(report["failure_reasons"])

    def test_observed_coordinator_failure_fails(self) -> None:
        snapshot = sustained_dashboard_snapshot()
        snapshot["llama"]["running"] = False
        rc, report = self._run([snapshot, snapshot])

        self.assertEqual(rc, 2)
        self.assertEqual(report["verdict"], "FAIL")

    def test_model_identity_mismatch_fails(self) -> None:
        snapshot = sustained_dashboard_snapshot()
        rc, report = self._run(
            [snapshot, snapshot],
            identity_results=[
                (False, ["model path mismatch"], {"expected": {}, "actual": {}})
            ],
        )

        self.assertEqual(rc, 2)
        self.assertEqual(report["verdict"], "FAIL")

    def test_runtime_exception_during_identity_preflight_fails(self) -> None:
        snapshot = sustained_dashboard_snapshot()
        rc, report = self._run(
            [snapshot, snapshot],
            identity_results=[RuntimeError("preflight runtime error")],
        )

        self.assertEqual(rc, 1)
        self.assertEqual(report["verdict"], "FAIL")

    def test_pid_change_fails(self) -> None:
        start = sustained_dashboard_snapshot()
        mid = sustained_dashboard_snapshot()
        mid["llama"]["pid"] = 9000
        end = sustained_dashboard_snapshot()
        end["llama"]["pid"] = 9000
        rc, report = self._run([start, mid, end])

        self.assertEqual(rc, 2)
        self.assertEqual(report["verdict"], "FAIL")
        self.assertFalse(report["checks"]["pid_stable"])

    def test_actual_placement_mismatch_fails(self) -> None:
        snapshot = sustained_dashboard_snapshot()
        snapshot["llama"]["placement_match"] = False
        rc, report = self._run([snapshot, snapshot])

        self.assertEqual(rc, 2)
        self.assertEqual(report["verdict"], "FAIL")

    def test_observed_completion_error_fails(self) -> None:
        snapshot = sustained_dashboard_snapshot()
        rc, report = self._run(
            [snapshot, snapshot, snapshot],
            completion={"ok": False, "error": "stream disconnected"},
        )

        self.assertEqual(rc, 2)
        self.assertEqual(report["verdict"], "FAIL")
        self.assertFalse(report["checks"]["all_requests_valid"])


if __name__ == "__main__":
    unittest.main()
