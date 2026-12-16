#!/usr/bin/env python3
"""Unit tests for Stage A pure helpers (no live server)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from stage_a_common import (
    ConfigIdentity,
    compare_config_identity,
    content_is_empty,
    decode_drop_first_vs_last,
    duty_cycle_metrics,
    expected_stage_a_identity,
    extract_delta_text,
    normalize_rpc_list,
    parse_launch_command,
    summarize_runs,
    truncation_flag,
)


class TestContentAndTruncation(unittest.TestCase):
    def test_empty_content(self) -> None:
        self.assertTrue(content_is_empty(""))
        self.assertTrue(content_is_empty("   \n\t"))
        self.assertTrue(content_is_empty(None))
        self.assertFalse(content_is_empty("ok"))

    def test_truncation_flag(self) -> None:
        self.assertTrue(
            truncation_flag(finish_reason="length", completion_tokens=32, max_tokens=32)
        )
        self.assertTrue(
            truncation_flag(finish_reason="stop", completion_tokens=256, max_tokens=256)
        )
        self.assertFalse(
            truncation_flag(finish_reason="stop", completion_tokens=10, max_tokens=32)
        )


class TestLaunchAndIdentity(unittest.TestCase):
    def test_parse_launch_command(self) -> None:
        cmd = (
            r"llama-server.exe -m D:\models\Qwen2.5-14B-Instruct-Q4_K_M.gguf "
            r"--rpc 127.0.0.1:50052,100.119.147.60:50053 "
            r"-c 2048 -b 128 -ub 64 -np 1 --device RPC0,RPC1,RPC2,RPC3 "
            r"--tensor-split 4,10,4,31"
        )
        parsed = parse_launch_command(cmd)
        self.assertEqual(parsed["ctx"], 2048)
        self.assertEqual(parsed["batch"], 128)
        self.assertEqual(parsed["ubatch"], 64)
        self.assertEqual(parsed["np"], 1)
        self.assertEqual(parsed["device"], "RPC0,RPC1,RPC2,RPC3")
        self.assertEqual(
            normalize_rpc_list(parsed["rpc"]),
            ["127.0.0.1:50052", "100.119.147.60:50053"],
        )

    def test_identity_mismatch_refuses(self) -> None:
        expected = expected_stage_a_identity(
            model_path=r"D:\models\Qwen2.5-14B-Instruct-Q4_K_M.gguf"
        )
        actual = ConfigIdentity(
            rpc=["127.0.0.1:50052"],
            device=["RPC0", "RPC1"],
            ctx=4096,
            batch=64,
            ubatch=32,
            np=1,
            model_path=r"D:\models\other.gguf",
            source="test",
        )
        ok, reasons = compare_config_identity(expected, actual)
        self.assertFalse(ok)
        self.assertTrue(any("rpc" in r for r in reasons))
        self.assertTrue(any("device" in r for r in reasons))
        self.assertTrue(any("ctx" in r for r in reasons))

    def test_identity_missing_device_refuses(self) -> None:
        expected = expected_stage_a_identity()
        actual = ConfigIdentity(
            rpc=expected.rpc,
            device=[],
            ctx=2048,
            batch=128,
            ubatch=64,
            np=1,
            model_path=r"D:\models\Qwen2.5-14B-Instruct-Q4_K_M.gguf",
            source="test",
        )
        ok, reasons = compare_config_identity(expected, actual)
        self.assertFalse(ok)
        self.assertTrue(any("device" in r for r in reasons))


class TestStreamDelta(unittest.TestCase):
    def test_extract_delta_text(self) -> None:
        self.assertEqual(
            extract_delta_text({"choices": [{"delta": {"content": "Hi"}}]}),
            "Hi",
        )
        self.assertEqual(extract_delta_text({"choices": []}), "")


class TestMetrics(unittest.TestCase):
    def test_summarize_empty_fails_all_ok(self) -> None:
        runs = [
            {"ok": True, "elapsed_s": 1.0, "decode_tok_s": 2.0, "ttft_ms": 100},
            {"ok": False, "elapsed_s": 1.0, "empty_content": True},
        ]
        s = summarize_runs(runs)
        self.assertEqual(s["n_ok"], 1)
        self.assertFalse(s["all_ok"])
        self.assertEqual(s["n_empty"], 1)

    def test_duty_cycle(self) -> None:
        d = duty_cycle_metrics(
            wall_elapsed_s=100.0, request_time_s=80.0, n_requests=10, n_ok=10
        )
        self.assertEqual(d["duty_cycle"], 0.8)
        self.assertEqual(d["idle_time_s"], 20.0)

    def test_decode_drop(self) -> None:
        t0 = 1000.0
        rows = []
        # First 10 min: decode ~2.0
        for i in range(5):
            rows.append({"t_mono": t0 + i * 60, "ok": True, "decode_tok_s": 2.0})
        # Last 10 min of 30: decode ~1.5 -> 25% drop
        for i in range(5):
            rows.append({"t_mono": t0 + 20 * 60 + i * 60, "ok": True, "decode_tok_s": 1.5})
        drop = decode_drop_first_vs_last(rows, total_minutes=30.0, window_minutes=10.0)
        self.assertTrue(drop["exceeds_threshold"])
        self.assertAlmostEqual(drop["drop_ratio"], 0.25, places=3)


if __name__ == "__main__":
    unittest.main()
