import unittest
from unittest import mock

import server


class LiveRefreshScopeTests(unittest.TestCase):
    def setUp(self):
        self.cache = {
            "rpc": list(server._cache.get("rpc") or []),
            "rpc_at": server._cache.get("rpc_at", 0.0),
            "live": list(server._cache.get("live") or []),
            "live_at": server._cache.get("live_at", 0.0),
            "endpoints": server._cache.get("endpoints", ""),
        }

    def tearDown(self):
        with server._lock:
            server._cache.update(self.cache)

    def test_core_refresh_skips_broad_worker_discovery(self):
        devices = [
            {
                "id": "RPC0",
                "endpoint": "192.168.250.3:50052",
                "total_mib": 2047,
                "free_mib": 1600,
            }
        ]
        with (
            mock.patch.object(server, "discover_live_workers") as discover,
            mock.patch.object(
                server,
                "_list_rpc_devices_resilient",
                return_value=devices,
            ) as resilient,
        ):
            result = server.refresh_rpc(force=True, scope="core")

        discover.assert_not_called()
        self.assertEqual(result[0]["id"], devices[0]["id"])
        self.assertEqual(result[0]["endpoint"], devices[0]["endpoint"])
        self.assertEqual(resilient.call_args.kwargs["timeout"], 8)
        self.assertEqual(
            resilient.call_args.args[0],
            server.get_core_profile().rpc_csv(),
        )

    def test_core_refresh_preserves_cached_non_core_worker_rows(self):
        core_device = {
            "id": "RPC0",
            "endpoint": "192.168.250.3:50052",
            "kind": "gpu",
            "total_mib": 2047,
            "free_mib": 1600,
        }
        cached_phone = {
            "id": "RPC5",
            "endpoint": "192.168.250.16:50052",
            "kind": "phone",
            "mobile": True,
            "total_mib": 7072,
            "free_mib": 3493,
            "allocatable_mib": 2469.0,
        }
        with server._lock:
            server._cache["rpc"] = [cached_phone]
            server._cache["rpc_at"] = 0.0
            server._cache["live"] = []
        with (
            mock.patch.object(
                server,
                "_list_rpc_devices_resilient",
                return_value=[core_device],
            ),
        ):
            result = server.refresh_rpc(force=True, scope="core")
        self.assertEqual([row["endpoint"] for row in result], ["192.168.250.3:50052"])
        with server._lock:
            cached_endpoints = {
                row["endpoint"] for row in server._cache["rpc"]
            }
        self.assertEqual(
            cached_endpoints,
            {"192.168.250.3:50052", "192.168.250.16:50052"},
        )

    def test_core_discovery_uses_only_named_profile_endpoints(self):
        rows = [
            {
                "name": "pc",
                "ip": "192.168.250.3",
                "os": "windows",
                "online": True,
                "probe_host": "192.168.250.3",
                "probe_port": 50052,
            },
            {
                "name": "cluster-server",
                "ip": "127.0.0.1",
                "os": "linux",
                "online": True,
                "probe_host": "127.0.0.1",
                "probe_port": 50053,
            },
        ]
        found = [
            {
                "name": row["name"],
                "ip": row["ip"],
                "os": row["os"],
                "port": row["probe_port"],
                "endpoint": f"{row['ip']}:{row['probe_port']}",
                "mobile": False,
            }
            for row in rows
        ]
        with (
            mock.patch.object(server, "cluster_peers") as broad_peers,
            mock.patch.object(server, "_core_probe_peers", return_value=rows),
            mock.patch.object(server, "_probe_worker", side_effect=found) as probe,
        ):
            result = server.discover_live_workers(force=True, scope="core")

        broad_peers.assert_not_called()
        self.assertEqual(probe.call_count, 2)
        self.assertEqual([row["endpoint"] for row in result], [
            "192.168.250.3:50052",
            "127.0.0.1:50053",
        ])

    def test_resilient_probe_does_not_run_joint_command_when_peer_is_down(self):
        per_peer = [{
            "id": "RPC0",
            "endpoint": "192.168.250.3:50052",
            "total_mib": 2047,
            "free_mib": 1600,
        }]
        with (
            mock.patch.object(server, "port_open", side_effect=[True, False]),
            mock.patch.object(server, "_list_rpc_devices", return_value=per_peer) as listing,
        ):
            result = server._list_rpc_devices_resilient(
                "192.168.250.3:50052,192.168.250.16:50052",
                timeout=8,
            )

        self.assertEqual(result[0]["id"], "RPC0")
        self.assertEqual(listing.call_count, 1)
        self.assertEqual(listing.call_args.args[0], "192.168.250.3:50052")
        self.assertEqual(listing.call_args.kwargs["timeout"], 8)


if __name__ == "__main__":
    unittest.main()
