import unittest
import time
from unittest import mock

import watchdog


class WatchdogProbeTests(unittest.TestCase):
    def setUp(self):
        watchdog.reset_watchdog_for_tests()

    def test_offline_when_tcp_closed(self):
        rows = watchdog.build_workers_status(
            [{"name": "pc", "endpoint": "10.0.0.1:50052"}],
            port_open=lambda *_a, **_k: False,
            list_devices=lambda _ep: [],
        )
        self.assertEqual(rows[0]["state"], watchdog.OFFLINE)

    def test_handshake_failed_when_port_open_no_devices(self):
        rows = watchdog.build_workers_status(
            [{"name": "pc", "endpoint": "10.0.0.1:50052"}],
            port_open=lambda *_a, **_k: True,
            list_devices=lambda _ep: [],
        )
        self.assertEqual(rows[0]["state"], watchdog.HANDSHAKE_FAILED)
        self.assertIn("list-devices", rows[0]["detail"])

    def test_ready_when_devices_answer(self):
        device = {
            "id": "RPC0",
            "endpoint": "10.0.0.1:50052",
            "total_mib": 8000,
            "free_mib": 4000,
        }
        rows = watchdog.build_workers_status(
            [{"name": "pc", "endpoint": "10.0.0.1:50052"}],
            port_open=lambda *_a, **_k: True,
            list_devices=lambda _ep: [device],
        )
        self.assertEqual(rows[0]["state"], watchdog.READY)
        self.assertIsNotNone(rows[0]["last_ok"])

    def test_transition_offline_handshake_ready(self):
        endpoint = "10.0.0.5:50053"
        row = {"name": "server", "endpoint": endpoint}
        port_seq = iter([False, True, True, True])

        def port_open(_h, _p, _t=1.0):
            return next(port_seq)

        device = {
            "id": "RPC0",
            "endpoint": endpoint,
            "total_mib": 4096,
            "free_mib": 2048,
        }
        list_seq = iter([[], [device], [device], [device]])

        def list_devices(_ep):
            return next(list_seq)

        s1 = watchdog.build_workers_status([row], port_open=port_open, list_devices=list_devices)
        self.assertEqual(s1[0]["state"], watchdog.OFFLINE)

        s2 = watchdog.build_workers_status([row], port_open=port_open, list_devices=list_devices)
        self.assertEqual(s2[0]["state"], watchdog.HANDSHAKE_FAILED)

        s3 = watchdog.build_workers_status([row], port_open=port_open, list_devices=list_devices)
        self.assertEqual(s3[0]["state"], watchdog.RECOVERING)

        with mock.patch.object(time, "time", return_value=time.time() + watchdog._RECOVERING_TTL + 1):
            s4 = watchdog.build_workers_status([row], port_open=port_open, list_devices=list_devices)
        self.assertEqual(s4[0]["state"], watchdog.READY)

    def test_ready_worker_goes_degraded_on_handshake_loss(self):
        endpoint = "127.0.0.1:50052"
        row = {"name": "pc", "endpoint": endpoint}
        device = {
            "id": "RPC0",
            "endpoint": endpoint,
            "total_mib": 8000,
            "free_mib": 7000,
        }

        watchdog.build_workers_status(
            [row],
            port_open=lambda *_a, **_k: True,
            list_devices=lambda _ep: [device],
        )
        rows = watchdog.build_workers_status(
            [row],
            port_open=lambda *_a, **_k: True,
            list_devices=lambda _ep: [],
        )
        self.assertEqual(rows[0]["state"], watchdog.DEGRADED)

    def test_loading_overlay_when_llama_not_ready(self):
        endpoint = "127.0.0.1:50052"
        rows = watchdog.build_workers_status(
            [{"name": "pc", "endpoint": endpoint}],
            port_open=lambda *_a, **_k: True,
            list_devices=lambda _ep: [
                {"id": "RPC0", "endpoint": endpoint, "total_mib": 100, "free_mib": 100}
            ],
            llama={"running": True, "ready": False, "rpc": endpoint},
        )
        self.assertEqual(rows[0]["state"], watchdog.LOADING)


class DeploymentStubTests(unittest.TestCase):
    def setUp(self):
        import distributed

        distributed.reset_deployment_for_tests()

    def test_inference_failure_opens_circuit(self):
        import distributed

        with mock.patch.object(distributed, "server_healthy", return_value=False):
            for _ in range(distributed.MAX_RESTART_ATTEMPTS):
                distributed.note_inference_failure("connection reset")
        dep = distributed.deployment_status()
        self.assertEqual(dep["state"], "FAILED")
        self.assertTrue(dep["circuit_open"])
        plan = distributed.restart_plan()
        self.assertEqual(plan["action"], "none")
        self.assertEqual(plan["reason"], "circuit_open")


if __name__ == "__main__":
    unittest.main()