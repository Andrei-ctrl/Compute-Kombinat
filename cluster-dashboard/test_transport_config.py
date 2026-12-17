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


if __name__ == "__main__":
    unittest.main()
