#!/usr/bin/env python3
"""Tests for capacity.py per-device pool calculator (Stage E)."""

from __future__ import annotations

import unittest

import capacity
from capacity import (
    EXAMPLE_COMBINED_RAM_MIB,
    EXAMPLE_VRAM_MIB,
    REF_14B_WEIGHT_MIB,
    REF_32B_WEIGHT_MIB_HIGH,
    REF_32B_WEIGHT_MIB_LOW,
    MemoryPool,
    account_pools,
    evaluate_capacity,
    example_cluster_pools,
    pools_from_rpc_devices,
    required_memory,
    worked_examples,
)


class CapacityTests(unittest.TestCase):
    def test_required_formula_includes_all_terms(self):
        req = required_memory(
            9000,
            kv_mib=400,
            compute_buffers_mib=192,
            rpc_overhead_mib=128,
            os_reserve_mib=1024,
            safety_reserve_mib=512,
            n_rpc_peers=2,
        )
        self.assertAlmostEqual(req.weights_mib, 9000)
        self.assertAlmostEqual(req.kv_mib, 400)
        self.assertAlmostEqual(req.compute_buffers_mib, 384)
        self.assertAlmostEqual(req.rpc_overhead_mib, 256)
        self.assertAlmostEqual(req.os_reserve_mib, 1024)
        self.assertAlmostEqual(req.safety_reserve_mib, 512)
        self.assertAlmostEqual(
            req.total_mib,
            9000 + 400 + 384 + 256 + 1024 + 512,
        )

    def test_cpu_ram_and_vram_are_separate_pools(self):
        pools = example_cluster_pools()
        accounts = account_pools(pools)
        kinds = {a.pool.kind for a in accounts if a.counted}
        self.assertEqual(kinds, {"cpu_ram", "vram"})
        totals_ram = sum(a.allocatable_mib for a in accounts if a.pool.kind == "cpu_ram")
        totals_vram = sum(a.allocatable_mib for a in accounts if a.pool.kind == "vram")
        self.assertGreater(totals_ram, 20_000)
        self.assertGreater(totals_vram, 2_000)
        self.assertLess(totals_vram, EXAMPLE_VRAM_MIB)

    def test_unified_mobile_pool_not_double_counted(self):
        pools = [
            MemoryPool("phone-cpu", "unified", 7000, 4000, host="10.0.0.9", shared_group="unified:10.0.0.9", device_id="RPC0"),
            MemoryPool("phone-gpu", "unified", 7000, 4000, host="10.0.0.9", shared_group="unified:10.0.0.9", device_id="RPC1"),
        ]
        accounts = account_pools(pools)
        counted = [a for a in accounts if a.counted]
        skipped = [a for a in accounts if not a.counted]
        self.assertEqual(len(counted), 1)
        self.assertEqual(len(skipped), 1)
        self.assertEqual(skipped[0].skip_reason, "shared_pool_already_counted")
        combined = sum(a.allocatable_mib for a in accounts)
        single = evaluate_capacity(
            [MemoryPool("phone", "unified", 7000, 4000, host="10.0.0.9", shared_group="unified:10.0.0.9")],
            weights_mib=100,
        )
        self.assertAlmostEqual(combined, single.combined_allocatable_mib)

    def test_can_load_true_usable_speed_unknown_without_measurement(self):
        pools = example_cluster_pools()
        v = evaluate_capacity(pools, REF_14B_WEIGHT_MIB, kv_mib=512)
        self.assertTrue(v.can_load)
        self.assertFalse(v.usable_speed)
        self.assertEqual(v.speed_status, "unknown")
        self.assertIsNone(v.measured_decode_tok_s)

    def test_14b_prediction_stays_distinct_from_supplied_free_memory(self):
        pools = [
            MemoryPool("core-ram", "cpu_ram", 32768, 24576, host="core", device_id="ram"),
            MemoryPool("core-vram", "vram", 4096, 3072, host="core", device_id="gpu0"),
        ]
        verdict = evaluate_capacity(pools, REF_14B_WEIGHT_MIB, kv_mib=512)
        report = verdict.as_dict()

        self.assertTrue(verdict.can_load)
        self.assertEqual(report["pools"][0]["free_mib"], 24576)
        self.assertEqual(report["pools"][1]["free_mib"], 3072)
        self.assertEqual(report["required"]["weights_mib"], REF_14B_WEIGHT_MIB)
        self.assertEqual(report["required"]["kv_mib"], 512)
        self.assertEqual(
            report["required"]["required_mib"],
            sum(report["required"][key] for key in (
                "weights_mib",
                "kv_mib",
                "compute_buffers_mib",
                "rpc_overhead_mib",
                "os_reserve_mib",
                "safety_reserve_mib",
            )),
        )

    def test_usable_speed_true_only_with_measurement(self):
        pools = example_cluster_pools()
        v = evaluate_capacity(
            pools,
            REF_14B_WEIGHT_MIB,
            kv_mib=512,
            measured_decode_tok_s=1.6,
            min_interactive_tok_s=1.0,
        )
        self.assertTrue(v.can_load)
        self.assertTrue(v.usable_speed)
        self.assertEqual(v.speed_status, "measured")

    def test_usable_speed_insufficient_when_below_min(self):
        pools = example_cluster_pools()
        v = evaluate_capacity(
            pools,
            REF_14B_WEIGHT_MIB,
            measured_decode_tok_s=0.2,
            min_interactive_tok_s=1.0,
        )
        self.assertTrue(v.can_load)
        self.assertFalse(v.usable_speed)
        self.assertEqual(v.speed_status, "insufficient")

    def test_worked_example_14b_fits_32b_band_reported(self):
        examples = worked_examples(kv_mib=512)
        self.assertAlmostEqual(examples["cluster"]["combined_ram_mib"], EXAMPLE_COMBINED_RAM_MIB)
        self.assertAlmostEqual(examples["cluster"]["vram_mib"], EXAMPLE_VRAM_MIB)

        v14 = examples["qwen25_14b_q4_k_m"]["verdict"]
        self.assertTrue(v14["can_load"])
        self.assertFalse(v14["usable_speed"])
        self.assertAlmostEqual(
            examples["qwen25_14b_q4_k_m"]["weight_mib"],
            REF_14B_WEIGHT_MIB,
        )

        band = examples["qwen25_32b_q4_placeholder"]
        self.assertEqual(band["weight_source"], "placeholder_18_22_gib_not_measured")
        self.assertAlmostEqual(band["weight_mib_low"], REF_32B_WEIGHT_MIB_LOW)
        self.assertAlmostEqual(band["weight_mib_high"], REF_32B_WEIGHT_MIB_HIGH)
        # Mid-band (~20 GiB) should still fit on ~36 GiB combined pools after reserves.
        self.assertTrue(band["verdict_mid"]["can_load"])
        self.assertFalse(band["verdict_mid"]["usable_speed"])
        # High band also expected to fit on 32+4 GiB with modest KV in this snapshot.
        self.assertTrue(band["verdict_high"]["can_load"])

    def test_insufficient_weights_cannot_load(self):
        pools = [
            MemoryPool("tiny-ram", "cpu_ram", 4096, 2048, host="pc", device_id="ram"),
        ]
        v = evaluate_capacity(pools, REF_14B_WEIGHT_MIB, kv_mib=512)
        self.assertFalse(v.can_load)
        self.assertFalse(v.usable_speed)
        self.assertLess(v.headroom_mib, 0)

    def test_explicit_32b_high_band_verdict_accounts_for_kv_and_reserves(self):
        pools = [
            MemoryPool(
                "core-ram",
                "cpu_ram",
                total_mib=32768,
                free_mib=24576,
                host="core",
                device_id="ram",
            ),
            MemoryPool(
                "core-vram",
                "vram",
                total_mib=4096,
                free_mib=3072,
                host="core",
                device_id="gpu0",
            ),
        ]
        verdict = evaluate_capacity(
            pools,
            weights_mib=REF_32B_WEIGHT_MIB_HIGH,
            kv_mib=1024,
        )
        self.assertTrue(verdict.can_load)
        self.assertFalse(verdict.usable_speed)
        required = verdict.as_dict()["required"]
        self.assertEqual(required["weights_mib"], REF_32B_WEIGHT_MIB_HIGH)
        self.assertEqual(required["kv_mib"], 1024)
        self.assertEqual(required["compute_buffers_mib"], 2 * capacity.COMPUTE_BUFFER_MIB)
        self.assertEqual(required["rpc_overhead_mib"], 2 * capacity.RPC_OVERHEAD_MIB)
        self.assertEqual(
            required["required_mib"],
            sum(required[key] for key in (
                "weights_mib",
                "kv_mib",
                "compute_buffers_mib",
                "rpc_overhead_mib",
                "os_reserve_mib",
                "safety_reserve_mib",
            )),
        )
        self.assertEqual(verdict.pools[0].pool.free_mib, 24576)
        self.assertEqual(verdict.pools[1].pool.free_mib, 3072)
        self.assertGreaterEqual(verdict.headroom_mib, 0)

    def test_pools_from_rpc_devices_classifies_kinds(self):
        pools = pools_from_rpc_devices(
            [
                {"endpoint": "10.0.0.1:50052", "id": "RPC0", "total_mib": 2048, "free_mib": 1600},
                {"endpoint": "10.0.0.1:50052", "id": "RPC1", "total_mib": 32000, "free_mib": 28000},
                {"endpoint": "10.0.0.9:50052", "id": "RPC0", "total_mib": 7000, "free_mib": 4000},
            ],
            phone_hosts={"10.0.0.9"},
        )
        by_id = {p.device_id + p.host: p.kind for p in pools}
        self.assertEqual(pools[0].kind, "vram")
        self.assertEqual(pools[1].kind, "cpu_ram")
        self.assertEqual(pools[2].kind, "unified")
        self.assertTrue(pools[2].shared_group.startswith("unified:"))
        del by_id

    def test_as_dict_round_trip_keys(self):
        v = evaluate_capacity(example_cluster_pools(), 1000.0)
        d = v.as_dict()
        for key in (
            "can_load",
            "usable_speed",
            "speed_status",
            "required",
            "ram_allocatable_mib",
            "vram_allocatable_mib",
            "combined_allocatable_mib",
            "headroom_mib",
            "pools",
            "notes",
        ):
            self.assertIn(key, d)
        for key in (
            "weights_mib",
            "kv_mib",
            "compute_buffers_mib",
            "rpc_overhead_mib",
            "os_reserve_mib",
            "required_mib",
        ):
            self.assertIn(key, d["required"])


if __name__ == "__main__":
    unittest.main()
