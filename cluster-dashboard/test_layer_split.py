import os
import unittest
from unittest import mock

import layer_split
from layer_split import (
    InsufficientCapacity,
    classify,
    resource_weight,
    schedule_layers,
    usable_mib,
    with_shares,
)


def _device(endpoint, total, free, ident="RPC0", **extra):
    row = {
        "id": ident,
        "endpoint": endpoint,
        "total_mib": total,
        "free_mib": free,
    }
    row.update(extra)
    return row


class LayerSplitTests(unittest.TestCase):
    def test_zero_free_memory_is_not_treated_as_total(self):
        self.assertEqual(usable_mib(0, 16000), 0)
        self.assertEqual(resource_weight("extra-cpu", 0, 16000), 0)

    def test_no_gpu_boost(self):
        """GPU and CPU with equal free memory must get equal usable weight."""
        gpu = usable_mib(4000, 4000, kind="gpu")
        cpu = usable_mib(4000, 16000, kind="pc-cpu")
        # GPU has smaller default safety than phone, but must NOT be 3× CPU.
        self.assertLess(gpu / max(cpu, 1e-6), 1.5)
        self.assertEqual(resource_weight("gpu", 4000, 4000), int(gpu))

    def test_exhausted_device_receives_no_share(self):
        devices = with_shares(
            [
                _device("10.0.0.8:50052", 32000, 0, "A"),
                _device("10.0.0.9:50052", 8000, 4000, "B"),
            ],
            1000,
            n_layers=10,
            min_devices=1,
        )
        endpoints = [device["endpoint"] for device in devices]
        self.assertNotIn("10.0.0.8:50052", endpoints)
        self.assertGreater(devices[0]["share"], 0.99)

    def test_oversized_model_is_rejected(self):
        with self.assertRaises(InsufficientCapacity):
            with_shares([_device("10.1.0.1:1", 16000, 2000)], 5000, min_devices=1)

    def test_share_follows_free_memory_not_total(self):
        devices = with_shares(
            [
                _device("10.2.0.1:1", 64000, 4096, "A"),
                _device("10.2.0.2:1", 8000, 3000, "B"),
            ],
            800,
            n_layers=8,
            min_devices=2,
        )
        by_endpoint = {device["endpoint"]: device for device in devices}
        self.assertEqual(len(by_endpoint), 2)
        big = by_endpoint["10.2.0.1:1"]
        self.assertLessEqual(big["share"], big["usable_mib"] / 800 + 1.0)

    def test_hetero_pc_classifies_by_pool_size(self):
        gpu, _ = classify("127.0.0.1:50052", 2047, 0, set())
        cpu, _ = classify("127.0.0.1:50052", 16000, 0, set())
        self.assertEqual(gpu, "gpu")
        self.assertEqual(cpu, "pc-cpu")

    def test_dynamic_phone_hosts_are_classified_as_phone(self):
        kind, _ = classify("100.120.223.74:50052", 8000, 0, {"100.120.223.74"})
        self.assertEqual(kind, "phone")
        with mock.patch.dict(os.environ, {"COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED": "1"}):
            devices = with_shares(
                [_device("100.120.223.74:50052", 16000, 12000, "P", sustained_qualification=True)],
                1000,
                phone_hosts={"100.120.223.74"},
                min_devices=1,
                n_layers=10,
            )
        self.assertEqual(devices[0]["kind"], "phone")

    def test_offline_worker_gets_no_layers(self):
        plan = schedule_layers(
            [
                _device("10.0.0.1:1", 16000, 8000, "A", online=True),
                _device("10.0.0.2:1", 16000, 8000, "B", worker="down"),
            ],
            model_mib=2000,
            n_layers=20,
            mode="fastest",
            min_devices=1,
            kv_mib=64,
        )
        self.assertTrue(plan.ok)
        endpoints = [d["endpoint"] for d in plan.devices]
        self.assertNotIn("10.0.0.2:1", endpoints)
        self.assertTrue(any(e["endpoint"] == "10.0.0.2:1" for e in plan.excluded))

    def test_balanced_split_is_order_independent_and_avoids_extreme_skew(self):
        base = [
            _device("192.168.250.3:50052", 2047, 1605, "RPC2", kind="gpu", device_key="pc|gpu"),
            _device("192.168.250.3:50052", 16269, 4321, "RPC3", kind="pc-cpu", device_key="pc|cpu"),
            _device("127.0.0.1:50053", 2294, 2227, "RPC0", kind="server-gpu", device_key="server|gpu"),
            _device("127.0.0.1:50053", 15880, 14209, "RPC1", kind="server-cpu", device_key="server|cpu"),
        ]
        n_layers = 48
        model_mib = 8566.0
        sizes = [model_mib / n_layers] * n_layers
        plans = []
        # Avoid ambient .env endpoint config influencing classification/defaults;
        # this regression test must be clean-environment deterministic.
        with mock.patch.multiple(
            layer_split,
            PC_ENDPOINT="",
            SERVER_ENDPOINT="",
            SERVER_PROBE_HOST="",
            PHONE_HOST="",
            SERVER_HOSTS=set(),
        ):
            for devices in (base, list(reversed(base))):
                plan = schedule_layers(
                    devices,
                    model_mib=model_mib,
                    n_layers=n_layers,
                    layer_sizes_mib=sizes,
                    mode="balanced",
                    ctx=2048,
                    kv_mib=896.0,
                    min_devices=2,
                )
                self.assertTrue(plan.ok, plan.error)
                plans.append(plan)
        first = {row["kind"]: row["layers"] for row in plans[0].devices}
        second = {row["kind"]: row["layers"] for row in plans[1].devices}
        self.assertEqual(first, second)
        # All four devices participate, and no single worker receives nearly
        # the whole 48-layer model (the old order-dependent tie chose 45).
        self.assertEqual(set(first), {"gpu", "pc-cpu", "server-gpu", "server-cpu"})
        self.assertEqual(sum(first.values()), n_layers)
        self.assertLess(max(first.values()), 30)
        self.assertGreater(first["pc-cpu"], 1)
        self.assertGreater(first["server-cpu"], 1)

    def test_one_layer_preview_relaxes_distributed_minimum(self):
        """Tiny catalog models must not fail because two layers cannot be split."""
        plan = schedule_layers(
            [
                _device("10.0.0.1:1", 16000, 8000, "A"),
                _device("10.0.0.2:1", 16000, 8000, "B"),
            ],
            model_mib=18.2,
            n_layers=1,
            mode="fastest",
            min_devices=2,
            kv_mib=64,
        )
        self.assertTrue(plan.ok, plan.error)
        self.assertEqual(sum(d["layers"] for d in plan.devices), 1)
        self.assertEqual(len(plan.devices), 1)

    def test_unequal_layer_sizes(self):
        sizes = [50.0] * 5 + [200.0] * 5  # later layers heavier
        plan = schedule_layers(
            [
                _device("10.0.0.1:1", 16000, 6000, "A"),
                _device("10.0.0.2:1", 16000, 6000, "B"),
            ],
            model_mib=sum(sizes),
            n_layers=10,
            layer_sizes_mib=sizes,
            mode="fastest",
            kv_mib=32,
            min_devices=2,
        )
        self.assertTrue(plan.ok, plan.error)
        self.assertEqual(sum(d["layers"] for d in plan.devices), 10)
        for d in plan.devices:
            self.assertLessEqual(d["estimated_weight_mib"], d["usable_mib"] + 1e-3)

    def test_layer_sizes_must_reconcile_with_total_model_weight(self):
        plan = schedule_layers(
            [_device("10.0.0.1:1", 16000, 8000, "A")],
            model_mib=384,
            n_layers=2,
            layer_sizes_mib=[192, 128],
            min_devices=1,
        )
        self.assertFalse(plan.ok)
        self.assertIn("Layer sizes do not reconcile", plan.error)

    def test_global_weights_can_make_boundary_layer_unplaceable(self):
        devices = [
            _device("10.0.0.1:1", 16000, 1072, "A", kind="cpu"),
            _device("10.0.0.2:1", 16000, 1072, "B", kind="cpu"),
        ]
        plan = schedule_layers(
            devices,
            model_mib=384,
            n_layers=2,
            layer_sizes_mib=[224, 160],
            kv_mib=64,
            min_devices=2,
        )
        self.assertFalse(plan.ok)
        self.assertIn("No valid contiguous partition", plan.error)

    def test_speed_aware_prefers_faster_device(self):
        plan = schedule_layers(
            [
                _device("10.0.0.1:1", 16000, 10000, "slow"),
                _device("10.0.0.2:1", 16000, 10000, "fast"),
            ],
            model_mib=2000,
            n_layers=20,
            mode="fastest",
            kv_mib=32,
            min_devices=2,
            layer_ms_by_endpoint={"10.0.0.1:1": 10.0, "10.0.0.2:1": 2.0},
        )
        self.assertTrue(plan.ok, plan.error)
        by_ep = {d["endpoint"]: d for d in plan.devices}
        self.assertGreater(by_ep["10.0.0.2:1"]["layers"], by_ep["10.0.0.1:1"]["layers"])

    def test_device_specific_cost_overrides_shared_endpoint_cost(self):
        devices = [
            _device("10.0.0.1:1", 16000, 10000, "CUDA0", kind="gpu"),
            _device("10.0.0.1:1", 16000, 10000, "CPU", kind="cpu"),
            _device("10.0.0.2:1", 16000, 10000, "CPU", kind="cpu"),
        ]
        plan = schedule_layers(
            devices,
            model_mib=1800,
            n_layers=18,
            mode="fastest",
            kv_mib=32,
            min_devices=2,
            layer_ms_by_endpoint={"10.0.0.1:1": 9.0},
            layer_ms_by_device={
                "10.0.0.1:1|CUDA0": 1.0,
                "10.0.0.1:1|CPU": 8.0,
                "10.0.0.2:1|CPU": 5.0,
            },
        )
        self.assertTrue(plan.ok, plan.error)
        by_key = {d["device_key"]: d for d in plan.devices}
        self.assertEqual(by_key["10.0.0.1:1|CUDA0"]["layer_ms"], 1.0)
        self.assertEqual(by_key["10.0.0.1:1|CPU"]["layer_ms"], 8.0)

    def test_device_key_keeps_same_endpoint_backends_distinct(self):
        plan = schedule_layers(
            [
                _device("10.0.0.1:1", 16000, 10000, "CUDA0", kind="gpu"),
                _device("10.0.0.1:1", 16000, 10000, "CPU", kind="cpu"),
            ],
            model_mib=1200,
            n_layers=12,
            mode="all_workers",
            kv_mib=32,
            min_devices=1,
        )
        self.assertTrue(plan.ok, plan.error)
        self.assertEqual(
            {row["device_key"] for row in plan.devices},
            {"10.0.0.1:1|CUDA0", "10.0.0.1:1|CPU"},
        )

    def test_all_workers_infeasible_reports_error(self):
        plan = schedule_layers(
            [
                _device("10.0.0.1:1", 16000, 900, "A"),
                _device("10.0.0.2:1", 16000, 900, "B"),
                _device("10.0.0.3:1", 16000, 900, "C"),
            ],
            model_mib=4000,
            n_layers=30,
            mode="all_workers",
            kv_mib=32,
        )
        self.assertFalse(plan.ok)
        self.assertIn("ALL WORKERS", plan.error)

    def test_collective_phone_quota_and_unqualified_exclusion(self):
        with mock.patch.dict(os.environ, {"COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED": "1"}):
            plan = schedule_layers(
                [
                    _device("10.0.0.1:1", 32000, 24000, "PC", kind="server-cpu"),
                    _device(
                        "10.0.1.1:50052",
                        16000,
                        12000,
                        "PHONE",
                        kind="phone",
                        qualified=True,
                        rpc_compatible=True,
                    ),
                    _device(
                        "10.0.2.1:50052",
                        8000,
                        7000,
                        "CAND",
                        kind="phone",
                        qualified=False,
                    ),
                ],
                model_mib=8566.0,
                n_layers=48,
                mode="collective",
                kv_mib=512,
                min_devices=1,
            )
            self.assertTrue(plan.ok, plan.error)
            self.assertEqual(plan.qualified_phones, 1)
            self.assertEqual(plan.phone_min_layers, 8)
            phone = next(row for row in plan.devices if row["mobile"])
            self.assertGreaterEqual(phone["layers"], 8)
            self.assertTrue(any(
                row.get("code") == "phone_awaiting_qualification"
                for row in plan.excluded
            ))


    def test_shared_phone_memory_not_double_counted(self):
        # Two backends on same phone host should not sum to 2× free RAM.
        with mock.patch.dict(os.environ, {"COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED": "1"}):
            plan = schedule_layers(
                [
                    _device("100.1.1.1:50052", 16000, 12000, "P0", sustained_qualification=True),
                    _device("100.1.1.1:50053", 16000, 12000, "P1", sustained_qualification=True),
                ],
                model_mib=1500,
                n_layers=12,
                phone_hosts={"100.1.1.1"},
                mode="fastest",
                kv_mib=32,
                min_devices=1,
            )
        self.assertTrue(plan.ok, plan.error)
        total_budget = sum(d["usable_mib"] for d in plan.devices)
        # Pool usable stays within one physical 12000 MiB pool (minus reserves).
        self.assertLess(total_budget, 12000)


if __name__ == "__main__":
    unittest.main()
