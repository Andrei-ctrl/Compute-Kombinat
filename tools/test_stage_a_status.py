"""Tests for Stage A+ dashboard-owned coordinator status."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from stage_a_status import (  # noqa: E402
    DashboardStatusError,
    fetch_dashboard_state,
    validate_dashboard_status,
)
from stage_a_workload import verify_skip_load_identity  # noqa: E402


RPC = ["127.0.0.1:50052", "100.120.220.60:50053"]


def dashboard_snapshot() -> dict:
    return {
        "llama": {
            "pid": 4821,
            "running": True,
            "ready": True,
            "healthy": True,
            "model": "Qwen2.5-14B-Instruct-Q4_K_M.gguf",
            "rpc": ",".join(RPC),
            "placement": {
                "predicted_devices": [{"id": f"RPC{i}"} for i in range(4)],
                "tensor_split": "4,10,4,31",
            },
            "actual_allocation": {
                "devices": [{"id": f"RPC{i}", "layers": n} for i, n in enumerate((4, 10, 4, 31))]
            },
            "placement_match": True,
            "placement_verification": "runtime_verified",
        },
        "workers_status": [
            {"endpoint": endpoint, "state": "READY"} for endpoint in RPC
        ],
    }


class DashboardStatusTests(unittest.TestCase):
    def test_reads_api_snapshot_from_dashboard_process(self) -> None:
        body = json.dumps(dashboard_snapshot()).encode()

        class Response:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return None

            def read(self):
                return body

        with patch("stage_a_status.urllib.request.urlopen", return_value=Response()) as open_url:
            state = fetch_dashboard_state("http://dashboard.test:8787/")

        self.assertIn("llama", state)
        self.assertEqual(open_url.call_args.args[0], "http://dashboard.test:8787/api/state")
        self.assertTrue(validate_dashboard_status(state)[0])

    def test_missing_api_status_is_unknown_not_a_crash(self) -> None:
        with patch(
            "stage_a_status.urllib.request.urlopen",
            side_effect=OSError("connection refused"),
        ):
            with self.assertRaisesRegex(
                DashboardStatusError, "coordinator state is unknown, not evidence of a server crash"
            ):
                fetch_dashboard_state("http://dashboard.test:8787")

    def test_rejects_missing_pid_instead_of_assuming_live_process(self) -> None:
        state = dashboard_snapshot()
        state["llama"]["pid"] = None

        ok, reasons, detail = validate_dashboard_status(state)

        self.assertFalse(ok)
        self.assertTrue(any("real coordinator PID" in reason for reason in reasons))
        self.assertIsNone(detail["coordinator"]["pid"])

    def test_rejects_inactive_worker_and_layer_placement_mismatch(self) -> None:
        state = dashboard_snapshot()
        state["workers_status"][1]["state"] = "FAILED"
        state["llama"]["placement_match"] = False

        ok, reasons, _detail = validate_dashboard_status(state)

        self.assertFalse(ok)
        self.assertTrue(any("not active" in reason for reason in reasons))
        self.assertTrue(any("layer placement" in reason for reason in reasons))

    def test_rejects_changed_device_order(self) -> None:
        state = dashboard_snapshot()
        state["llama"]["placement"]["predicted_devices"].reverse()

        ok, reasons, _detail = validate_dashboard_status(state)

        self.assertFalse(ok)
        self.assertTrue(any("device order mismatch" in reason for reason in reasons))

    def test_rejects_missing_or_mismatched_actual_allocation(self) -> None:
        missing = dashboard_snapshot()
        missing["llama"]["actual_allocation"] = None
        ok, reasons, _detail = validate_dashboard_status(missing)
        self.assertFalse(ok)
        self.assertTrue(any("actual allocation device order mismatch" in r for r in reasons))

        mismatch = dashboard_snapshot()
        mismatch["llama"]["actual_allocation"]["devices"][2]["id"] = "RPC9"
        ok, reasons, _detail = validate_dashboard_status(mismatch)
        self.assertFalse(ok)
        self.assertTrue(any("actual allocation device order mismatch" in r for r in reasons))

    def test_rejects_unverifiable_layer_placement(self) -> None:
        state = dashboard_snapshot()
        state["llama"]["placement_match"] = None

        ok, reasons, detail = validate_dashboard_status(state)

        self.assertFalse(ok)
        self.assertIn("dashboard cannot verify actual layer placement", reasons)
        self.assertEqual(detail["placement_check"], "unverified")

    def test_api_coordinator_status_supplies_model_identity(self) -> None:
        state = dashboard_snapshot()
        state["llama"]["model_info"] = {
            "path": r"D:\models\Qwen2.5-14B-Instruct-Q4_K_M.gguf",
            "ctx": 2048,
        }
        launch = (
            r"llama-server.exe -m D:\models\Qwen2.5-14B-Instruct-Q4_K_M.gguf "
            r"--rpc 127.0.0.1:50052,100.120.220.60:50053 "
            r"-c 2048 -b 128 -ub 64 -np 1 --device RPC0,RPC1,RPC2,RPC3 "
            r"--tensor-split 4,10,4,31"
        )
        with (
            patch("stage_a_workload.resolve_expected_model_path", return_value=state["llama"]["model_info"]["path"]),
            patch("stage_a_workload.fetch_props", return_value={}),
            patch("stage_a_workload._find_latest_launch_command", return_value=launch),
        ):
            ok, reasons, detail = verify_skip_load_identity(state["llama"])

        self.assertTrue(ok, reasons)
        self.assertEqual(detail["actual"]["model_path"], state["llama"]["model_info"]["path"])


if __name__ == "__main__":
    unittest.main()
