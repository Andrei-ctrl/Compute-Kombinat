#!/usr/bin/env python3
"""Tests for the offline load-mode experiment planner and Qwen3.5 dry-run check."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = Path(__file__).resolve().parent
DASHBOARD = ROOT / "cluster-dashboard"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(DASHBOARD))

import load_mode_matrix as planner  # noqa: E402
from test_memory_planning_integration import (  # noqa: E402
    _saved_qwen35_devices,
    _write_qwen35_gguf,
)


class LoadModeMatrixPlannerTests(unittest.TestCase):
    def test_matrix_covers_only_safe_modes_with_fixed_constraints(self):
        plan = planner.build_matrix_plan(tensor_split="4, 10, 4, 31")
        self.assertTrue(plan["offline_only"])
        self.assertFalse(plan["executes_live_loads"])
        cells = plan["matrix"]["cells"]
        self.assertEqual(
            [cell["load_mode"] for cell in cells],
            ["auto", "mmap", "dio", "none"],
        )
        self.assertEqual(
            plan["matrix"]["fixed"]["allowed_load_modes"],
            ["auto", "mmap", "dio", "none"],
        )
        self.assertEqual(
            set(plan["matrix"]["fixed"]["refused_load_modes"]),
            {"mlock", "mmap+mlock"},
        )
        fixed = plan["matrix"]["fixed"]
        self.assertEqual(fixed["cache"], "off")
        self.assertEqual(fixed["rpc_scope"], "local-only")
        self.assertEqual(fixed["launch_profile"], "server-only")
        self.assertEqual(fixed["rpc_endpoint"], "127.0.0.1:50053")
        self.assertEqual(fixed["context"], 2048)
        self.assertEqual(fixed["optimized_tensor_split"], "4,10,4,31")
        for cell in cells:
            env = cell["env"]
            self.assertEqual(env["LLAMA_LOAD_MODE"], cell["load_mode"])
            self.assertEqual(env["COMPUTE_KOMBINAT_SAFE_RUNTIME"], "1")
            self.assertEqual(env["COMPUTE_KOMBINAT_LAUNCH_PROFILE"], "server-only")
            self.assertEqual(env["SERVER_ENDPOINT"], "127.0.0.1:50053")
            self.assertEqual(env["LAN_RPC_ENDPOINTS"], "127.0.0.1:50053")
            self.assertEqual(env["RPC_ENDPOINTS"], "127.0.0.1:50053")
            self.assertEqual(env["COMPUTE_KOMBINAT_SAFE_TENSOR_SPLIT"], "4,10,4,31")
            self.assertFalse(cell["cache"]["enabled"])
            self.assertIn("--moe-cache-mib", cell["cache"]["forbidden_flags"])
            self.assertEqual(
                cell["expected_runtime_args"],
                [
                    "-fa",
                    "off",
                    "--no-warmup",
                    "--load-mode",
                    cell["load_mode"],
                    "--fit",
                    "off",
                ],
            )
        self.assertTrue(
            any("stories15M" in item for item in plan["restore_requirements"])
        )
        self.assertTrue(
            any("mlock" in item for item in plan["safety_requirements"])
        )

    def test_load_mode_and_endpoint_validation_fails_closed(self):
        for bad in ("mlock", "mmap+mlock", "MMAP+MLOCK", "", "auto --rpc evil", None):
            with self.assertRaises(planner.PlanError):
                planner.validate_load_mode(bad)
        for mode in ("AUTO", " mmap ", "DIO", "none"):
            self.assertIn(planner.validate_load_mode(mode), planner.ALLOWED_LOAD_MODES)
        for endpoint in (
            "192.168.250.3:50052",
            "100.120.220.60:50053",
            "0.0.0.0:50053",
            "localhost",
            "127.0.0.1:99999",
            "",
        ):
            with self.assertRaises(planner.PlanError):
                planner.validate_local_only_endpoint(endpoint)
        self.assertEqual(
            planner.validate_local_only_endpoint("127.0.0.1:50053"),
            "127.0.0.1:50053",
        )
        self.assertEqual(
            planner.validate_local_only_endpoint("[::1]:50053"),
            "[::1]:50053",
        )
        with self.assertRaises(planner.PlanError):
            planner.build_matrix_plan(local_rpc_endpoint="10.0.0.2:50053")
        with self.assertRaises(planner.PlanError):
            planner.build_matrix_plan(tensor_split="1,0,2")
        with self.assertRaises(planner.PlanError):
            planner.build_matrix_plan(schedule_mode="unknown")

    def test_optimized_split_is_optional_but_flagged(self):
        plan = planner.build_matrix_plan()
        fixed = plan["matrix"]["fixed"]
        self.assertIsNone(fixed["optimized_tensor_split"])
        self.assertEqual(fixed["optimized_split_status"], "requires_preview_override")
        for cell in plan["matrix"]["cells"]:
            self.assertNotIn("COMPUTE_KOMBINAT_SAFE_TENSOR_SPLIT", cell["env"])

    def test_cli_prints_json_and_markdown_without_executing(self):
        out = io.StringIO()
        with redirect_stdout(out):
            rc = planner.main(["--tensor-split", "1,39"])
        self.assertEqual(rc, 0)
        payload = json.loads(out.getvalue())
        self.assertFalse(payload["executes_live_loads"])

        out = io.StringIO()
        with redirect_stdout(out):
            rc = planner.main(["--markdown", "--tensor-split", "1,39"])
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("# Offline load-mode matrix", text)
        self.assertIn("LM4-NONE", text)
        self.assertIn("Restore requirements", text)

        source = (TOOLS / "load_mode_matrix.py").read_text(encoding="utf-8")
        for forbidden in ("subprocess", "urlopen", "Popen", "os.system"):
            self.assertNotIn(forbidden, source)

    def test_qwen35_saved_fixture_preview_and_admission_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            model, _sizes = _write_qwen35_gguf(Path(tmp) / "qwen35.gguf")
            result = planner.check_preview_admission(
                model,
                _saved_qwen35_devices(),
                ctx=2048,
                mode="balanced",
                coordinator_memory={
                    "available_mib": 4096,
                    "total_mib": 32768,
                    "source": "test_fixture",
                },
            )
        self.assertTrue(result["ok"], result.get("error"))
        self.assertTrue(result["offline_only"])
        self.assertEqual(result["devices_source"], "provided")
        preview = result["preview"]
        self.assertEqual(preview["architecture"], "qwen35moe")
        self.assertEqual(preview["n_layers"], 40)
        self.assertEqual(preview["transformer_blocks"], 40)
        self.assertEqual(preview["prediction_blocks"], 1)
        self.assertEqual(preview["prediction_layers"], [40])
        self.assertAlmostEqual(preview["total_weight_mib"], 16314.469, places=3)
        self.assertEqual(
            sum(row["layers"] for row in preview["predicted_devices"]), 40
        )
        self.assertTrue(result["admission"]["ok"])
        self.assertFalse(result["admission"]["prediction"]["charged_to_rpc"])
        self.assertFalse(result["admission"]["prediction"]["loaded"])
        self.assertIn("-m", result["command"]["argv"])
        self.assertNotIn("--load-mode", result["command"]["argv"])


if __name__ == "__main__":
    unittest.main()
