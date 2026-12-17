#!/usr/bin/env python3
"""Tests for device_profiles persistent JSON store."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import device_profiles


class DeviceProfilesTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "device_profiles.json"

    def tearDown(self):
        self._tmp.cleanup()

    def test_load_missing_is_empty(self):
        store = device_profiles.load_profiles(self.path)
        self.assertEqual(store["backends"], {})

    def test_upsert_and_maps(self):
        device_profiles.upsert_backend(
            "10.0.0.1:50052",
            {
                "cpu_id": "host-a-cpu",
                "gpu_id": "gpu0",
                "ram_mib": 32000,
                "vram_mib": 8192,
                "shared_memory_group": "pc",
                "rpc_compatible": True,
                "engine_version": "b1234",
                "layer_ms": 2.5,
                "rtt_ms": 8.0,
                "prompt_tok_s": None,  # unknown — must stay null
                "decode_tok_s": 40.0,
                "thermal": False,
                "sustained_notes": "stable 10m",
                "last_benchmark_at": "2026-04-01T12:00:00+00:00",
            },
            path=self.path,
        )
        # Second backend with only RTT measured
        device_profiles.upsert_backend(
            "10.0.0.2:50052",
            {"rtt_ms": 12.0, "gpu_id": "phone-adreno"},
            path=self.path,
        )

        store = device_profiles.load_profiles(self.path)
        a = store["backends"]["10.0.0.1:50052"]
        self.assertEqual(a["cpu_id"], "host-a-cpu")
        self.assertEqual(a["layer_ms"], 2.5)
        self.assertIsNone(a["prompt_tok_s"])
        self.assertEqual(a["decode_tok_s"], 40.0)

        b = store["backends"]["10.0.0.2:50052"]
        self.assertIsNone(b["layer_ms"])
        self.assertIsNone(b["ram_mib"])
        self.assertEqual(b["rtt_ms"], 12.0)

        layer_map = device_profiles.get_layer_ms_map(self.path)
        self.assertEqual(layer_map, {"10.0.0.1:50052": 2.5})

        rtt_map = device_profiles.get_rtt_map(self.path)
        self.assertEqual(rtt_map["10.0.0.1:50052"], 8.0)
        self.assertEqual(rtt_map["10.0.0.2:50052"], 12.0)

    def test_upsert_does_not_invent_measurements(self):
        row = device_profiles.upsert_backend("ep:1", {"gpu_id": "x"}, path=self.path)
        for key in (
            "prompt_tok_s",
            "decode_tok_s",
            "layer_ms",
            "rtt_ms",
            "ram_mib",
            "vram_mib",
            "last_benchmark_at",
        ):
            self.assertIsNone(row[key], msg=f"{key} must remain None")

    def test_partial_update_preserves_prior(self):
        device_profiles.upsert_backend(
            "ep:1",
            {"layer_ms": 3.0, "rtt_ms": 5.0},
            path=self.path,
        )
        device_profiles.upsert_backend("ep:1", {"rtt_ms": 6.0}, path=self.path)
        store = device_profiles.load_profiles(self.path)
        self.assertEqual(store["backends"]["ep:1"]["layer_ms"], 3.0)
        self.assertEqual(store["backends"]["ep:1"]["rtt_ms"], 6.0)

    def test_invalidate_measured_clears_perf_only(self):
        device_profiles.upsert_backend(
            "ep:1",
            {"gpu_id": "1050", "layer_ms": 9.0, "decode_tok_s": 2.0},
            path=self.path,
        )
        n = device_profiles.invalidate_measured(
            "ep:1", path=self.path, reason="runtime change"
        )
        self.assertEqual(n, 1)
        row = device_profiles.load_profiles(self.path)["backends"]["ep:1"]
        self.assertEqual(row["gpu_id"], "1050")
        self.assertIsNone(row["layer_ms"])
        self.assertIsNone(row["decode_tok_s"])
        self.assertEqual(device_profiles.get_layer_ms_map(self.path), {})

    def test_device_specific_maps_use_backend_id(self):
        device_profiles.upsert_backend(
            "ep:1",
            {"backend_id": "CUDA0", "layer_ms": 1.5, "rtt_ms": 4.0},
            path=self.path,
        )
        self.assertEqual(
            device_profiles.get_layer_ms_by_device(self.path), {"ep:1|CUDA0": 1.5}
        )
        self.assertEqual(
            device_profiles.get_rtt_by_device(self.path), {"ep:1|CUDA0": 4.0}
        )


if __name__ == "__main__":
    unittest.main()
