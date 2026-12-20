import json
import tempfile
import unittest
from pathlib import Path

from worker_registry import WorkerRegistry


class WorkerRegistryTests(unittest.TestCase):
    def _payload(self):
        return {
            "device_id": "galaxy-s23",
            "platform": "android",
            "endpoints": {"lan": "192.168.250.16:50052", "tailscale": "100.120.223.74:50052"},
            "capabilities": {"rpc": True, "backends": ["Vulkan"]},
        }

    def test_register_is_idempotent_across_endpoints(self):
        registry = WorkerRegistry()
        first = registry.register(self._payload())
        second = registry.register({**self._payload(), "registration_token": first["registration_token"], "endpoints": {"lan": "192.168.250.16:50052"}})
        self.assertEqual(first["device_id"], second["device_id"])
        self.assertEqual(len(registry.snapshot()), 1)
        self.assertEqual(second["endpoints"]["tailscale"], "100.120.223.74:50052")
        self.assertNotIn("token_hash", registry.snapshot()[0])

    def test_heartbeat_and_metrics_do_not_qualify_inference(self):
        registry = WorkerRegistry()
        registered = registry.register(self._payload())
        token = registered["registration_token"]
        row = registry.heartbeat("galaxy-s23", token=token, observed_at=100.0)
        row = registry.metrics("galaxy-s23", {"memory_available_mib": 4096}, token=token, observed_at=101.0)
        self.assertEqual(row["agent_state"], "ready")
        self.assertNotIn("membership", row)
        self.assertEqual(row["metrics"]["memory_available_mib"], 4096)

    def test_stale_expiry_is_explicit(self):
        registry = WorkerRegistry(heartbeat_ttl_s=10)
        token = registry.register(self._payload())["registration_token"]
        registry.heartbeat("galaxy-s23", token=token, observed_at=100.0)
        self.assertEqual(registry.expire_stale(now=105.0), [])
        expired = registry.expire_stale(now=111.0)
        self.assertEqual(expired[0]["agent_state"], "stale")

    def test_persistence_is_atomic_and_reloadable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "workers.json"
            registry = WorkerRegistry(path)
            registered = registry.register(self._payload())
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema_version"], 1)
            reloaded = WorkerRegistry(path)
            self.assertEqual(reloaded.snapshot()[0]["device_id"], "galaxy-s23")
            self.assertTrue(reloaded.authenticate("galaxy-s23", registered["registration_token"]))

    def test_invalid_token_is_rejected(self):
        registry = WorkerRegistry()
        registry.register(self._payload())
        with self.assertRaises(PermissionError):
            registry.heartbeat("galaxy-s23", token="wrong")

    def test_lan_mobile_registration_is_visible_without_fabricated_resources(self):
        registry = WorkerRegistry()
        registered = registry.register({
            "device_id": "galaxy-s23-lan", "platform": "android",
            "endpoints": {"lan": "192.168.250.16:50052"},
            "capabilities": {"rpc": False},
        })
        self.assertEqual(registered["endpoints"]["lan"], "192.168.250.16:50052")
        heartbeat = registry.heartbeat("galaxy-s23-lan",
            token=registered["registration_token"], observed_at=50.0)
        self.assertEqual(heartbeat["agent_state"], "ready")
        self.assertNotIn("metrics", heartbeat)
        row = registry.snapshot()[0]
        self.assertEqual(row["device_id"], "galaxy-s23-lan")
        for key in ("metrics", "resources", "membership", "memory_total_mib",
                    "memory_available_mib", "vram_total_mib", "vram_available_mib"):
            self.assertNotIn(key, row)

    def test_explicit_ram_vram_metrics_are_stored_verbatim_without_membership(self):
        registry = WorkerRegistry()
        token = registry.register(self._payload())["registration_token"]
        telemetry = {"memory_total_mib": 8000, "memory_available_mib": 3600,
                     "vram_total_mib": 4096, "vram_available_mib": 3000}
        row = registry.metrics("galaxy-s23", telemetry, token=token, observed_at=123.0)
        self.assertEqual(row["metrics"], telemetry)
        self.assertEqual(row["metrics_observed_at"], 123.0)
        for key in ("membership", "resources", "memory_total_mib", "memory_available_mib",
                    "vram_total_mib", "vram_available_mib"):
            self.assertNotIn(key, row)
        self.assertEqual(registry.snapshot()[0]["metrics"], telemetry)
        self.assertNotIn("token_hash", registry.snapshot()[0])

    def test_metrics_keep_worker_alive(self):
        registry = WorkerRegistry()
        registered = registry.register(self._payload())
        registry.metrics(
            "galaxy-s23",
            {"memory_available_mib": 4096, "worker_state": "running"},
            token=registered["registration_token"],
            observed_at=100.0,
        )
        row = registry.snapshot()[0]
        self.assertEqual(row["last_heartbeat_at"], 100.0)
        self.assertEqual(row["agent_state"], "running")
        self.assertFalse(row["stale"])


if __name__ == "__main__":
    unittest.main()
