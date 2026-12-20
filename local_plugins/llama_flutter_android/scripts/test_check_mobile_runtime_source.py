#!/usr/bin/env python3
"""Tests for the mobile runtime source/metadata guard."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_mobile_runtime_source as guard  # noqa: E402


class MobileRuntimeGuardTest(unittest.TestCase):
    def setUp(self) -> None:
        self.pin = json.loads(guard.PIN_PATH.read_text(encoding="utf-8"))

    def test_current_pinned_sources_and_metadata_pass(self) -> None:
        result = guard.run_checks(self.pin)
        self.assertTrue(result["ok"])
        self.assertEqual(result["android"]["rpc_protocol"], "12.0.0")
        self.assertEqual(result["ios"]["rpc_protocol"], "12.0.0")
        self.assertEqual(result["android"], {**result["ios"], "tree": result["android"]["tree"]})
        self.assertGreater(result["source_files"], 1000)

    def test_wrong_pinned_protocol_is_rejected(self) -> None:
        pin = dict(self.pin)
        pin["rpc_protocol"] = "7.0.0"
        with self.assertRaises(guard.CheckError):
            guard.run_checks(pin)

    def test_wrong_coordinator_protocol_is_rejected(self) -> None:
        pin = dict(self.pin)
        pin["coordinator_rpc_protocol"] = "7.0.0"
        with self.assertRaises(guard.CheckError):
            guard.run_checks(pin)

    def test_wrong_pinned_commit_is_rejected(self) -> None:
        pin = dict(self.pin)
        pin["commit"] = "deadbeef" * 5
        with self.assertRaises(guard.CheckError):
            guard.run_checks(pin)


if __name__ == "__main__":
    unittest.main()
