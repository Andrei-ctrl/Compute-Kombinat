import unittest

import server


class MobileTelemetryStateTests(unittest.TestCase):
    def test_registered_metrics_match_by_endpoint_and_populate_ram(self):
        peer = {
            "name": "galaxy-s23",
            "ip": "192.168.250.16",
            "tailscale_ip": "100.120.223.74",
        }
        row = {
            "device_id": "s23-agent",
            "name": "galaxy-s23",
            "endpoints": {"tailscale": "100.120.223.74:8788"},
            "metrics": {
                "memory_total_mib": 7424,
                "memory_available_mib": 3600,
                "memory_allocatable_mib": 2576,
                "vram_total_mib": 4096,
                "vram_available_mib": 3000,
            },
            "metrics_observed_at": 10.0,
        }
        matched = server._worker_telemetry_for_peer(peer, [row])
        self.assertIs(matched, row)
        self.assertEqual(server._telemetry_mib(row["metrics"], "memory_total_mib", "memory_total_bytes"), 7424)
        self.assertEqual(server._telemetry_mib(row["metrics"], "vram_available_mib", "vram_available_bytes"), 3000)

    def test_allocatable_memory_is_distinct_from_system_available(self):
        metrics = {
            "memory_available_mib": 900,
            "memory_allocatable_mib": 0,
            "memory_reserve_mib": 1024,
        }
        self.assertEqual(server._telemetry_mib(metrics, "memory_available_mib", "memory_available_bytes"), 900)
        self.assertEqual(server._telemetry_mib(metrics, "memory_allocatable_mib", "memory_allocatable_bytes"), 0)

    def test_bytes_payload_is_converted_and_stale_rows_are_ignored(self):
        peer = {"name": "galaxy-s10", "ip": "192.168.250.17"}
        stale = {
            "device_id": "galaxy-s10",
            "endpoints": {"lan": "192.168.250.17:8788"},
            "stale": True,
        }
        self.assertIsNone(server._worker_telemetry_for_peer(peer, [stale]))
        self.assertEqual(
            server._telemetry_mib({"memory_available_bytes": 2 * 1024 * 1024}, "memory_available_mib", "memory_available_bytes"),
            2,
        )

    def test_missing_mobile_telemetry_stays_unknown(self):
        peer = {"name": "iphone-15", "ip": "192.168.250.8"}
        self.assertIsNone(server._worker_telemetry_for_peer(peer, []))


if __name__ == "__main__":
    unittest.main()
