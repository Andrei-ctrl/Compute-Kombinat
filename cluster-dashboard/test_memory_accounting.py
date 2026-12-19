import unittest

from layer_split import schedule_layers, usable_mib
from memory_accounting import (
    HANDSHAKE_FAILED,
    cluster_capacity,
    correct_mobile_device_memory,
    estimate_mobile_available_mib,
    infer_handshake_failed_endpoints,
    mobile_free_looks_inflated,
    unified_reported_free_mib,
    account_endpoints,
    EndpointMemoryAccount,
    ReserveBreakdown,
)


def _device(endpoint, total, free, **extra):
    row = {
        "endpoint": endpoint,
        "total_mib": total,
        "free_mib": free,
        "id": extra.pop("id", "RPC0"),
    }
    row.update(extra)
    return row


class MemoryAccountingTests(unittest.TestCase):
    def test_hetero_pc_gpu_and_cpu_separate_pools(self):
        accounts = account_endpoints(
            [
                _device("127.0.0.1:50052", 2047, 1600, id="RPC0"),
                _device("127.0.0.1:50052", 16000, 8000, id="RPC1"),
            ],
            phone_hosts=set(),
            online_endpoints={"127.0.0.1:50052"},
        )
        kinds = {getattr(a, "shared_group", a.endpoint): a.kind for a in accounts}
        self.assertIn("gpu", kinds.values())
        self.assertIn("pc-cpu", kinds.values())
        groups = {a.shared_group for a in accounts}
        self.assertEqual(len(groups), 2)
        self.assertGreater(unified_reported_free_mib(accounts), 9000)

    def test_unified_phone_reported_free_counted_once(self):
        accounts = account_endpoints(
            [
                _device("100.1.1.1:50052", 8000, 4000),
                _device("100.1.1.1:50053", 8000, 4000),
            ],
            phone_hosts={"100.1.1.1"},
            online_endpoints={"100.1.1.1:50052", "100.1.1.1:50053"},
        )
        self.assertLess(unified_reported_free_mib(accounts), 8000)
        self.assertEqual(unified_reported_free_mib(accounts), 4000)

    def test_offline_endpoint_not_deployable(self):
        summary = cluster_capacity(
            [
                _device("10.0.0.1:1", 16000, 8000),
                _device("10.0.0.2:1", 16000, 8000, worker="down"),
            ],
            online_endpoints={"10.0.0.1:1"},
        )
        self.assertEqual(len(summary.deployable_endpoints), 1)
        by_ep = {e.endpoint: e for e in summary.endpoints}
        self.assertTrue(by_ep["10.0.0.1:1"].deployable)
        self.assertFalse(by_ep["10.0.0.2:1"].deployable)
        self.assertEqual(by_ep["10.0.0.2:1"].exclusion, "offline")
        self.assertAlmostEqual(summary.allocatable_mib, by_ep["10.0.0.1:1"].allocatable_mib)

    def test_handshake_failed_excluded(self):
        summary = cluster_capacity(
            [_device("10.0.0.3:1", 8000, 4000, rpc_status=HANDSHAKE_FAILED)],
            online_endpoints={"10.0.0.3:1"},
            handshake_failed_endpoints={"10.0.0.3:1"},
        )
        self.assertEqual(len(summary.deployable_endpoints), 0)
        excl = summary.endpoints[0]
        self.assertEqual(excl.exclusion, "handshake_failed")
        self.assertIn(HANDSHAKE_FAILED, excl.excluded_reason)

    def test_infer_handshake_when_missing_from_rpc_list(self):
        configured = ["10.0.0.9:50052", "10.0.0.1:50052"]
        devices = [_device("10.0.0.1:50052", 16000, 8000)]
        online = {"10.0.0.9:50052", "10.0.0.1:50052"}
        failed = infer_handshake_failed_endpoints(configured, devices, online_endpoints=online)
        self.assertEqual(failed, {"10.0.0.9:50052"})

    def test_insufficient_capacity_reflected_in_summary(self):
        summary = cluster_capacity(
            [_device("10.0.0.1:1", 16000, 500)],
            online_endpoints={"10.0.0.1:1"},
            kv_mib_total=32,
            model_weight_mib=5000,
        )
        self.assertFalse(summary.sufficient_for_model())
        self.assertEqual(len(summary.deployable_endpoints), 0)
        plan = schedule_layers(
            [_device("10.0.0.1:1", 16000, 500)],
            model_mib=5000,
            n_layers=10,
            min_devices=1,
            kv_mib=32,
        )
        self.assertFalse(plan.ok)
        self.assertIn("Need", plan.error)

    def test_reserve_fields_present(self):
        summary = cluster_capacity(
            [_device("10.0.0.1:1", 16000, 8000)],
            online_endpoints={"10.0.0.1:1"},
            kv_mib_total=64,
        ).as_dict()
        for key in (
            "physical_total_mib",
            "reported_free_mib",
            "allocatable_mib",
            "safety_reserve_mib",
            "kv_reserve_mib",
            "compute_buffers_mib",
            "rpc_overhead_mib",
        ):
            self.assertIn(key, summary)
        ep = summary["endpoints"][0]
        self.assertIn("safety_reserve_mib", ep)
        self.assertGreater(ep["allocatable_mib"], 0)

    def test_reserve_breakdown_total(self):
        rb = ReserveBreakdown(100, 64, 192, 128)
        self.assertEqual(rb.total_mib, 484)

    def test_inflated_android_heap_matches_privatelm_available(self):
        # S10-class: RPC advertises full heap; PrivateLM shows ~4.4 GB MemAvailable.
        s10_total = int(7.25 * 1024)
        self.assertTrue(mobile_free_looks_inflated(s10_total, s10_total))
        s10 = estimate_mobile_available_mib(s10_total, s10_total, "android")
        self.assertAlmostEqual(s10 / 1024.0, 4.4, delta=0.35)
        # S23-class ~4 GB available of ~6.9 GB.
        s23_total = int(6.91 * 1024)
        s23 = estimate_mobile_available_mib(s23_total, s23_total, "android")
        self.assertAlmostEqual(s23 / 1024.0, 4.0, delta=0.35)

    def test_inflated_ios_heap_matches_privatelm_usable(self):
        total = 4096
        usable = estimate_mobile_available_mib(total, total, "iOS")
        self.assertAlmostEqual(usable / 1024.0, 2.9, delta=0.15)

    def test_realistic_mobile_free_is_trusted(self):
        # Already looks like MemAvailable — do not discount further.
        self.assertEqual(estimate_mobile_available_mib(7424, 4500, "android"), 4500)
        self.assertFalse(mobile_free_looks_inflated(7424, 4500))

    def test_correct_mobile_device_memory_rewrites_phone_only(self):
        rows = correct_mobile_device_memory(
            [
                _device("100.1.1.1:50052", 7424, 7424),
                _device("127.0.0.1:50052", 16000, 16000),
            ],
            phone_hosts={"100.1.1.1"},
            endpoint_os={"100.1.1.1": "android", "127.0.0.1": "windows"},
        )
        phone, pc = rows
        self.assertLess(phone["free_mib"], phone["total_mib"])
        self.assertEqual(phone.get("free_mib_raw"), 7424)
        self.assertEqual(pc["free_mib"], 16000)
        self.assertNotIn("free_mib_raw", pc)
        self.assertEqual(phone["memory_source"], "estimated_available")
        self.assertEqual(pc["memory_source"], "rpc_free")

    def test_reachable_mobile_without_rpc_telemetry_has_no_placement_capacity(self):
        device = _device("192.168.250.16:50052", 0, 0, worker="up")
        summary = cluster_capacity([device], phone_hosts={"192.168.250.16"},
                                   online_endpoints={"192.168.250.16:50052"})
        row = summary.endpoints[0]
        self.assertEqual(row.kind, "phone")
        self.assertFalse(row.deployable)
        self.assertEqual(row.exclusion, "no_usable_memory")
        self.assertEqual(summary.deployable_endpoints, [])
        self.assertEqual(summary.allocatable_mib, 0.0)
        plan = schedule_layers([device], model_mib=500, n_layers=8,
                               phone_hosts={"192.168.250.16"},
                               online_endpoints={"192.168.250.16:50052"}, min_devices=1)
        self.assertFalse(plan.ok)
        self.assertEqual(plan.devices, [])

    def test_qualified_worker_explicit_free_and_total_memory_telemetry(self):
        device = _device("10.0.0.4:50052", 16000, 9000)
        summary = cluster_capacity([device], online_endpoints={"10.0.0.4:50052"},
                                   kv_mib_total=64)
        row = summary.endpoints[0]
        expected = usable_mib(9000, 16000, kind="extra-cpu", kv_mib=64)
        self.assertTrue(row.deployable)
        self.assertEqual(row.physical_total_mib, 16000)
        self.assertEqual(row.reported_free_mib, 9000)
        self.assertEqual(row.allocatable_mib, expected)
        plan = schedule_layers([device], model_mib=500, n_layers=8, kv_mib=64,
                               online_endpoints={"10.0.0.4:50052"}, min_devices=1)
        self.assertTrue(plan.ok)
        self.assertEqual(plan.devices[0]["total_mib"], 16000)
        self.assertEqual(plan.devices[0]["free_mib"], 9000)

    def test_explicit_ram_and_vram_telemetry_stay_separate_pools(self):
        summary = cluster_capacity([
            _device("10.0.0.4:50052", 32000, 24000, id="RPC0"),
            _device("10.0.0.4:50052", 4096, 3072, id="RPC1"),
        ], online_endpoints={"10.0.0.4:50052"})
        rows = {row.kind: row for row in summary.endpoints}
        self.assertEqual(set(rows), {"extra-cpu", "extra-gpu"})
        self.assertAlmostEqual(rows["extra-cpu"].allocatable_mib,
                               usable_mib(24000, 32000, kind="extra-cpu"))
        self.assertAlmostEqual(rows["extra-gpu"].allocatable_mib,
                               usable_mib(3072, 4096, kind="extra-gpu"))
        self.assertEqual(summary.reported_free_mib, 27072)
        self.assertTrue(all(row.deployable for row in summary.endpoints))

    def test_mobile_explicit_realistic_free_is_not_estimated_or_fabricated(self):
        rows = correct_mobile_device_memory([_device("192.168.250.16:50052", 7424, 3500)],
                                            phone_hosts={"192.168.250.16"},
                                            endpoint_os={"192.168.250.16": "android"})
        self.assertEqual(rows[0]["free_mib"], 3500)
        self.assertEqual(rows[0]["memory_source"], "rpc_free")
        self.assertNotIn("free_mib_raw", rows[0])

    def test_mobile_without_memory_telemetry_does_not_invent_free_memory(self):
        self.assertEqual(estimate_mobile_available_mib(0, 0, "android"), 0)
        rows = correct_mobile_device_memory([_device("192.168.250.16:50052", 0, 0)],
                                            phone_hosts={"192.168.250.16"},
                                            endpoint_os={"192.168.250.16": "android"})
        self.assertEqual(rows[0]["free_mib"], 0)
        self.assertEqual(rows[0]["memory_source"], "rpc_free")
        self.assertNotIn("free_mib_raw", rows[0])


if __name__ == "__main__":
    unittest.main()
