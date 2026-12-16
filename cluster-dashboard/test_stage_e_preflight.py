#!/usr/bin/env python3
"""Focused tests for the offline Stage E capacity preflight CLI."""

from __future__ import annotations

import contextlib
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import stage_e_preflight


def _gguf_string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _valid_gguf(path: Path) -> None:
    # One F32 tensor with 4 elements gives a real 16-byte tensor weight.
    tensor = (
        _gguf_string("blk.0.weight")
        + struct.pack("<I", 1)
        + struct.pack("<q", 4)
        + struct.pack("<I", 0)
        + struct.pack("<Q", 0)
    )
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 1, 0) + tensor)


def _pool(total_mib: float = 10000, free_mib: float = 10000) -> dict:
    return {
        "name": "local-ram",
        "kind": "cpu_ram",
        "total_mib": total_mib,
        "free_mib": free_mib,
        "host": "localhost",
        "device_id": "ram0",
        "shared_group": "",
    }


class StageEPreflightTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.gguf = self.root / "tiny.gguf"
        _valid_gguf(self.gguf)
        self.pools_json = self.root / "pools.json"
        self.pools_json.write_text(json.dumps([_pool()]), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_valid_local_gguf_and_pool_snapshot_produce_json_verdict(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = stage_e_preflight.main(
                ["--gguf", str(self.gguf), "--pools-json", str(self.pools_json)]
            )
        result = json.loads(stdout.getvalue())
        self.assertEqual(code, 0)
        self.assertAlmostEqual(result["weight_mib"], 16 / (1024 * 1024))
        self.assertTrue(result["can_load"])
        self.assertEqual(result["capacity"]["required"]["kv_mib"], 64.0)
        self.assertEqual(result["memory_observed"]["status"], "unverified")
        self.assertEqual(result["memory_observed"]["free_mib"], 10000)
        self.assertEqual(result["memory_predicted"]["weight_source"], "local_gguf_profile")
        self.assertEqual(result["memory_predicted"]["required"]["kv_mib"], 64.0)

    def test_speed_is_unknown_without_measurement(self):
        pools = stage_e_preflight.load_pools(self.pools_json)
        result = stage_e_preflight.build_preflight(self.gguf, pools, kv_mib=0)
        self.assertEqual(result["speed_status"], "unknown")
        self.assertIsNone(result["measured_decode_tok_s"])
        self.assertFalse(result["usable_speed"])

    def test_kv_and_context_overrides_are_reported(self):
        pools = stage_e_preflight.load_pools(self.pools_json)
        result = stage_e_preflight.build_preflight(
            self.gguf, pools, kv_mib=128, context_tokens=4096
        )
        self.assertEqual(result["kv_mib"], 128)
        self.assertEqual(result["kv_source"], "explicit")
        self.assertEqual(result["context_tokens"], 4096)
        self.assertEqual(result["capacity"]["required"]["kv_mib"], 128)

    def test_explicit_speed_is_passed_through_as_measured(self):
        pools = stage_e_preflight.load_pools(self.pools_json)
        result = stage_e_preflight.build_preflight(
            self.gguf,
            pools,
            kv_mib=0,
            measured_decode_tok_s=3.5,
        )
        self.assertEqual(result["speed_status"], "measured")
        self.assertEqual(result["measured_decode_tok_s"], 3.5)

    def test_insufficient_capacity_is_reported_without_speed_claim(self):
        pools = stage_e_preflight.load_pools(self.pools_json)
        tiny_pools = [stage_e_preflight.MemoryPool(
            name="tiny",
            kind="cpu_ram",
            total_mib=100,
            free_mib=100,
            host="localhost",
        )]
        result = stage_e_preflight.build_preflight(self.gguf, tiny_pools, kv_mib=0)
        self.assertFalse(result["can_load"])
        self.assertEqual(result["speed_status"], "unknown")

    def test_malformed_snapshot_fails_cleanly(self):
        self.pools_json.write_text('{"pools":[{"name":"incomplete"}]}', encoding="utf-8")
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = stage_e_preflight.main(
                ["--gguf", str(self.gguf), "--pools-json", str(self.pools_json)]
            )
        self.assertEqual(code, 2)
        result = json.loads(stdout.getvalue())
        self.assertFalse(result["ok"])
        self.assertIn("missing required fields", result["error"])

    def test_missing_and_malformed_gguf_fail(self):
        pools = stage_e_preflight.load_pools(self.pools_json)
        with self.assertRaisesRegex(ValueError, "profiling failed"):
            stage_e_preflight.build_preflight(self.root / "missing.gguf", pools)
        malformed = self.root / "bad.gguf"
        malformed.write_bytes(b"not a gguf")
        with self.assertRaisesRegex(ValueError, "profiling failed"):
            stage_e_preflight.build_preflight(malformed, pools)

    def test_network_paths_are_rejected_before_access(self):
        with patch.object(Path, "resolve", side_effect=AssertionError("accessed")):
            with self.assertRaisesRegex(ValueError, "network share"):
                stage_e_preflight._local_path(r"\\server\share\model.gguf", "GGUF")

    def test_relative_paths_are_rejected_before_access(self):
        relative_paths = ("relative.gguf", "C:models\\model.gguf")
        with patch.object(Path, "resolve", side_effect=AssertionError("resolved")):
            for label in ("GGUF", "pools JSON"):
                for raw_path in relative_paths:
                    with self.subTest(path=raw_path, label=label):
                        with self.assertRaisesRegex(ValueError, "must be absolute"):
                            stage_e_preflight._local_path(raw_path, label)

    def test_cli_help_describes_operator_supplied_snapshot(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), self.assertRaises(SystemExit) as raised:
            stage_e_preflight.main(["--help"])
        self.assertEqual(raised.exception.code, 0)
        help_text = " ".join(stdout.getvalue().split())
        self.assertIn("operator-supplied", help_text)
        self.assertIn("not probed or verified live", help_text)


if __name__ == "__main__":
    unittest.main()
