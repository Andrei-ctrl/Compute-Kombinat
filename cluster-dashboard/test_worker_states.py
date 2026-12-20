from concurrent.futures import ThreadPoolExecutor
import unittest

import watchdog
import worker_states


class WorkerStateLadderTests(unittest.TestCase):
    def setUp(self):
        worker_states.reset_worker_states_for_tests()
        watchdog.reset_watchdog_for_tests()

    def test_device_metadata_is_advisory_and_does_not_qualify_worker(self):
        endpoint = "100.120.223.74:50052"
        worker_states.note_discovered(endpoint, name="galaxy-s23")
        row = worker_states.update_device_metadata(
            endpoint,
            platform="android",
            mobile=True,
            capabilities={"rpc": True, "draft": True, "backends": ["vulkan"]},
            resources={"memory_available_mib": 4200, "sampled_at": "test"},
        )
        self.assertEqual(row["state"], worker_states.DISCOVERED)
        self.assertTrue(row["mobile"])
        self.assertEqual(row["capabilities"]["backends"], ["vulkan"])
        self.assertEqual(row["resources"]["memory_available_mib"], 4200)
        self.assertFalse(worker_states.is_inference_member(row["state"]))

    def test_list_devices_stops_at_individually_verified(self):
        ep = "10.0.0.1:50052"
        row = worker_states.note_discovered(ep, name="pc")
        self.assertEqual(row["state"], worker_states.DISCOVERED)
        self.assertTrue(worker_states.is_discovery_only(row["state"]))
        self.assertFalse(worker_states.is_inference_member(row["state"]))

        row = worker_states.note_individually_verified(ep)
        self.assertEqual(row["state"], worker_states.INDIVIDUALLY_VERIFIED)
        self.assertTrue(worker_states.is_discovery_only(row["state"]))
        self.assertFalse(worker_states.is_inference_member(row["state"]))
        self.assertEqual(worker_states.inference_membership(), [])

    def test_membership_requires_explicit_joint_and_qualify(self):
        ep = "10.0.0.2:50052"
        worker_states.note_individually_verified(ep)

        blocked = worker_states.mark_inference_qualified(ep)
        self.assertEqual(blocked["state"], worker_states.INDIVIDUALLY_VERIFIED)
        self.assertIn("blocked", blocked["detail"])

        blocked_active = worker_states.mark_active_worker(ep)
        self.assertEqual(blocked_active["state"], worker_states.INDIVIDUALLY_VERIFIED)

        joint = worker_states.note_jointly_verified(ep)
        self.assertEqual(joint["state"], worker_states.JOINTLY_VERIFIED)
        self.assertTrue(worker_states.is_inference_member(joint["state"]))

        qualified = worker_states.mark_inference_qualified(ep)
        self.assertEqual(qualified["state"], worker_states.INFERENCE_QUALIFIED)

        active = worker_states.mark_active_worker(ep)
        self.assertEqual(active["state"], worker_states.ACTIVE_WORKER)
        self.assertTrue(worker_states.is_serving(active["state"]))
        self.assertEqual(worker_states.inference_membership(), [ep])

    def test_any_failure_quarantines_until_requalify(self):
        ep = "10.0.0.3:50053"
        worker_states.note_individually_verified(ep)
        worker_states.note_jointly_verified(ep)
        worker_states.mark_inference_qualified(ep)
        worker_states.mark_active_worker(ep)

        q = worker_states.quarantine(ep, reason="rpc peer lost")
        self.assertEqual(q["state"], worker_states.QUARANTINED)
        self.assertEqual(q["quarantine_reason"], "rpc peer lost")
        self.assertIsNone(q["last_ok_at"])
        self.assertFalse(worker_states.is_inference_member(q["state"]))
        self.assertEqual(worker_states.inference_membership(), [])

        # Probe success alone must not clear quarantine or restore membership.
        still = worker_states.sync_from_probe(
            ep, tcp_ok=True, list_devices_ok=True, detail="list-devices ok"
        )
        self.assertEqual(still["state"], worker_states.QUARANTINED)

        restarted = worker_states.requalify(ep, to_state=worker_states.DISCOVERED)
        self.assertEqual(restarted["state"], worker_states.DISCOVERED)
        self.assertIsNone(restarted["quarantine_reason"])
        self.assertIsNone(restarted["last_ok_at"])

        # Still discovery-only after post-quarantine list-devices.
        again = worker_states.note_individually_verified(ep)
        self.assertEqual(again["state"], worker_states.INDIVIDUALLY_VERIFIED)
        self.assertFalse(worker_states.is_inference_member(again["state"]))
        self.assertEqual(again["recovery_attempts"], 0)

        joint = worker_states.note_jointly_verified(ep)
        self.assertEqual(joint["state"], worker_states.JOINTLY_VERIFIED)
        self.assertFalse(worker_states.is_serving(joint["state"]))
        qualified = worker_states.mark_inference_qualified(ep)
        self.assertEqual(qualified["state"], worker_states.INFERENCE_QUALIFIED)
        self.assertFalse(worker_states.is_serving(qualified["state"]))
        active = worker_states.mark_active_worker(ep)
        self.assertEqual(active["state"], worker_states.ACTIVE_WORKER)
        self.assertTrue(worker_states.is_serving(active["state"]))

    def test_requalify_cannot_skip_to_membership(self):
        ep = "10.0.0.4:50052"
        worker_states.quarantine(ep, reason="fail")
        with self.assertRaises(ValueError):
            worker_states.requalify(ep, to_state=worker_states.INFERENCE_QUALIFIED)

    def test_bounded_recovery_attempts(self):
        ep = "10.0.0.5:50052"
        worker_states.quarantine(ep, reason="fail")
        self.assertTrue(worker_states.can_attempt_recovery(ep))
        self.assertEqual(worker_states.recovery_attempts_remaining(ep), 1)

        worker_states.record_recovery_attempt(ep, detail="reload core")
        self.assertFalse(worker_states.can_attempt_recovery(ep))
        self.assertEqual(worker_states.recovery_attempts_remaining(ep), 0)

        quarantined_at = worker_states.get_worker(ep)["quarantined_at"]
        duplicate = worker_states.quarantine(ep, reason="repeated probe failure")
        self.assertEqual(duplicate["recovery_attempts"], 1)
        self.assertEqual(duplicate["quarantined_at"], quarantined_at)
        self.assertFalse(worker_states.can_attempt_recovery(ep))

        # Exhausted: still quarantined, no unlimited loop.
        again = worker_states.record_recovery_attempt(ep)
        self.assertEqual(again["state"], worker_states.QUARANTINED)
        self.assertIn("exhausted", again["detail"])

    def test_recovery_budget_claim_is_atomic(self):
        ep = "10.0.0.8:50052"
        worker_states.quarantine(ep, reason="lost")
        with ThreadPoolExecutor(max_workers=8) as pool:
            claims = list(
                pool.map(
                    lambda _index: worker_states.claim_recovery_attempt(ep),
                    range(16),
                )
            )
        self.assertEqual(sum(claim is not None for claim in claims), 1)
        self.assertEqual(worker_states.get_worker(ep)["recovery_attempts"], 1)

    def test_export_for_recovery_stub(self):
        ep = "10.0.0.6:50052"
        worker_states.note_individually_verified(ep)
        worker_states.quarantine(ep, reason="peer crash")
        payload = worker_states.export_for_recovery()
        self.assertEqual(payload["quarantined"], worker_states.QUARANTINED)
        self.assertIn("api", payload)
        self.assertEqual(payload["default_max_recovery_attempts"], 1)
        self.assertTrue(any(w["endpoint"] == ep for w in payload["workers"]))
        self.assertEqual(payload["inference_members"], [])

    def test_requalify_requires_quarantine_and_probe_rejects_empty_endpoint(self):
        ep = "10.0.0.7:50052"
        worker_states.note_individually_verified(ep)
        with self.assertRaises(ValueError):
            worker_states.requalify(ep)
        with self.assertRaises(ValueError):
            worker_states.sync_from_probe(
                "", tcp_ok=True, list_devices_ok=True
            )
        self.assertEqual(worker_states.get_state(ep), worker_states.INDIVIDUALLY_VERIFIED)


class DeviceLifecycleExplanationTests(unittest.TestCase):
    def test_protocol_mismatch_uses_parsed_probe_version(self):
        import membership_policy as mp

        parsed = mp.parse_rpc_protocol_mismatch("RPC server version mismatch: 7.0.0")
        self.assertEqual(parsed["reason"], "RPC 7 detected · RPC 12 required")
        lifecycle = mp.device_lifecycle(
            {
                "endpoint": "10.0.1.1:50052",
                "platform": "android",
                "online": True,
                "ram_free": 4 * 1024 * 1024 * 1024,
                "probe_error": "RPC server version mismatch: 7.0.0",
            }
        )
        self.assertEqual(lifecycle["exclusion_code"], "rpc_protocol_mismatch")
        self.assertEqual(lifecycle["exclusion_reason"], "RPC 7 detected · RPC 12 required")

    def test_offline_phone_and_serving_stages(self):
        import membership_policy as mp

        offline = mp.device_lifecycle(
            {"endpoint": "10.0.1.1:50052", "platform": "ios", "online": False}
        )
        self.assertEqual(offline["exclusion_reason"], "iPhone offline")
        serving = mp.device_lifecycle(
            {
                "endpoint": "10.0.0.1:50052",
                "platform": "linux",
                "online": True,
                "worker": "up",
                "ram_free": 8 * 1024 * 1024 * 1024,
                "memory_source": "local_memory",
                "qualified": True,
                "rpc_compatible": True,
                "serving": True,
            }
        )
        self.assertEqual(serving["participation"], "Serving")
        self.assertEqual(serving["lifecycle_stage"], "Serving")


class WatchdogMembershipIntegrationTests(unittest.TestCase):
    def setUp(self):
        worker_states.reset_worker_states_for_tests()
        watchdog.reset_watchdog_for_tests()

    def test_ready_probe_is_not_inference_member(self):
        endpoint = "127.0.0.1:50052"
        device = {
            "id": "RPC0",
            "endpoint": endpoint,
            "total_mib": 8000,
            "free_mib": 4000,
        }
        rows = watchdog.build_workers_status(
            [{"name": "pc", "endpoint": endpoint}],
            port_open=lambda *_a, **_k: True,
            list_devices=lambda _ep: [device],
        )
        self.assertEqual(rows[0]["state"], watchdog.READY)
        self.assertEqual(rows[0]["membership"], worker_states.INDIVIDUALLY_VERIFIED)
        self.assertFalse(rows[0]["inference_member"])
        self.assertEqual(worker_states.inference_membership(), [])

    def test_peer_fail_transitions_to_quarantined(self):
        endpoint = "127.0.0.1:50052"
        row = {"name": "pc", "endpoint": endpoint}
        device = {
            "id": "RPC0",
            "endpoint": endpoint,
            "total_mib": 8000,
            "free_mib": 7000,
        }

        # Climb to ActiveWorker, then fail via watchdog.
        worker_states.note_individually_verified(endpoint, name="pc")
        worker_states.note_jointly_verified(endpoint)
        worker_states.mark_inference_qualified(endpoint)
        worker_states.mark_active_worker(endpoint)

        watchdog.build_workers_status(
            [row],
            port_open=lambda *_a, **_k: True,
            list_devices=lambda _ep: [device],
        )
        failed = watchdog.build_workers_status(
            [row],
            port_open=lambda *_a, **_k: True,
            list_devices=lambda _ep: [],
        )
        self.assertEqual(failed[0]["state"], watchdog.DEGRADED)
        self.assertEqual(failed[0]["membership"], worker_states.QUARANTINED)
        self.assertFalse(failed[0]["inference_member"])
        self.assertTrue(worker_states.is_quarantined(endpoint))

    def test_watchdog_probe_does_not_consume_recovery_attempt(self):
        endpoint = "10.0.0.9:50053"
        row = {"name": "server", "endpoint": endpoint}
        device = {
            "id": "RPC0",
            "endpoint": endpoint,
            "total_mib": 4096,
            "free_mib": 2048,
        }

        # Establish READY then quarantine via failure.
        watchdog.build_workers_status(
            [row],
            port_open=lambda *_a, **_k: True,
            list_devices=lambda _ep: [device],
        )
        worker_states.note_jointly_verified(endpoint)
        worker_states.mark_inference_qualified(endpoint)
        worker_states.mark_active_worker(endpoint)

        watchdog.build_workers_status(
            [row],
            port_open=lambda *_a, **_k: False,
            list_devices=lambda _ep: [],
        )
        self.assertEqual(worker_states.get_state(endpoint), worker_states.QUARANTINED)

        # Next successful probe enters RECOVERING and records one attempt.
        recovering = watchdog.build_workers_status(
            [row],
            port_open=lambda *_a, **_k: True,
            list_devices=lambda _ep: [device],
        )
        self.assertEqual(recovering[0]["state"], watchdog.RECOVERING)
        # Membership stays quarantined until explicit requalify.
        self.assertEqual(recovering[0]["membership"], worker_states.QUARANTINED)
        self.assertTrue(worker_states.can_attempt_recovery(endpoint))
        self.assertEqual(worker_states.get_worker(endpoint)["recovery_attempts"], 0)


if __name__ == "__main__":
    unittest.main()
