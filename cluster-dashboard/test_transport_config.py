import unittest
from unittest import mock

import server


class TransportConfigTests(unittest.TestCase):
    def test_explicit_transport_lists_are_selected(self):
        with mock.patch.object(server, "RPC_ENDPOINTS", "fallback:1"), mock.patch.object(server, "LAN_RPC_ENDPOINTS", "lan:2"), mock.patch.object(server, "TAILSCALE_RPC_ENDPOINTS", "tail:3"):
            with mock.patch.object(server, "TRANSPORT_MODE", "lan"):
                self.assertEqual(server.configured_rpc_endpoints(), ["lan:2"])
            with mock.patch.object(server, "TRANSPORT_MODE", "tailscale"):
                self.assertEqual(server.configured_rpc_endpoints(), ["tail:3"])
            with mock.patch.object(server, "TRANSPORT_MODE", "auto"):
                self.assertEqual(server.configured_rpc_endpoints(), ["lan:2"])

    def test_empty_transport_list_uses_legacy_fallback(self):
        with mock.patch.object(server, "RPC_ENDPOINTS", "fallback:1"), mock.patch.object(server, "LAN_RPC_ENDPOINTS", ""), mock.patch.object(server, "TAILSCALE_RPC_ENDPOINTS", ""), mock.patch.object(server, "TRANSPORT_MODE", "lan"):
            self.assertEqual(server.configured_rpc_endpoints(), ["fallback:1"])

    def test_lan_rpc_selection_is_independent_from_tailscale_telemetry(self):
        with (
            mock.patch.object(server, "RPC_ENDPOINTS", "fallback:1"),
            mock.patch.object(server, "LAN_RPC_ENDPOINTS", "192.168.250.3:50052,192.168.250.14:50053"),
            mock.patch.object(server, "TAILSCALE_RPC_ENDPOINTS", "100.120.221.9:50052,100.120.220.60:50053"),
            mock.patch.object(server, "tailscale_peers", side_effect=AssertionError("RPC selection must not read Tailscale telemetry")),
        ):
            for mode in ("lan", "auto"):
                with mock.patch.object(server, "TRANSPORT_MODE", mode):
                    self.assertEqual(server.configured_rpc_endpoints(), ["192.168.250.3:50052", "192.168.250.14:50053"])

    def test_lan_peer_identity_survives_tailscale_online_telemetry(self):
        tailscale_rows = [{"name": "pc", "ip": "100.120.221.9", "os": "windows", "online": True}]
        lan_rows = [{
            "name": "pc", "ip": "192.168.250.3", "os": "windows", "online": False,
            "lan_online": False, "tailscale_online": False,
            "status": "LAN peer reachable; RPC unavailable",
        }]
        for mode in ("lan", "auto"):
            with (
                mock.patch.object(server, "TRANSPORT_MODE", mode),
                mock.patch.object(server, "tailscale_peers", return_value=tailscale_rows),
                mock.patch.object(server, "configured_lan_peers", return_value=lan_rows),
            ):
                peer = server.cluster_peers()[0]
            self.assertEqual(peer["ip"], "192.168.250.3")
            self.assertEqual(peer["tailscale_ip"], "100.120.221.9")
            self.assertEqual(peer["transport"], "lan")
            self.assertFalse(peer["online"])
            self.assertTrue(peer["tailscale_online"])


if __name__ == "__main__":
    unittest.main()
