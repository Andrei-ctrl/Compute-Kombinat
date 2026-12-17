import unittest

from transport import (
    TRANSPORT_AUTO,
    TRANSPORT_LAN,
    TRANSPORT_TAILSCALE,
    merge_registry,
    resolve_endpoints,
)


class TransportRegistryTests(unittest.TestCase):
    def setUp(self):
        self.registry = merge_registry(
            [
                {"id": "server", "lan_endpoint": "192.168.250.14:50053"},
                {"id": "server", "tailscale_endpoint": "100.120.220.60:50053"},
                {"id": "pc", "lan": "127.0.0.1:50052", "tailscale": "100.120.221.9:50052"},
            ]
        )

    def test_merges_addresses_by_stable_identity(self):
        self.assertEqual(set(self.registry), {"pc", "server"})
        self.assertEqual(self.registry["server"].lan, "192.168.250.14:50053")
        self.assertEqual(self.registry["server"].tailscale, "100.120.220.60:50053")

    def test_auto_prefers_lan_and_falls_back(self):
        self.assertEqual(
            resolve_endpoints(self.registry, TRANSPORT_AUTO),
            [("pc", "127.0.0.1:50052"), ("server", "192.168.250.14:50053")],
        )
        self.assertEqual(
            resolve_endpoints(self.registry, TRANSPORT_AUTO, reachable={"100.120.220.60:50053"}),
            [("server", "100.120.220.60:50053")],
        )

    def test_explicit_mode_does_not_fallback(self):
        self.assertEqual(resolve_endpoints(self.registry, TRANSPORT_LAN), [("pc", "127.0.0.1:50052"), ("server", "192.168.250.14:50053")])
        self.assertEqual(resolve_endpoints(self.registry, TRANSPORT_TAILSCALE), [("pc", "100.120.221.9:50052"), ("server", "100.120.220.60:50053")])

    def test_invalid_mode_rejected(self):
        with self.assertRaises(ValueError):
            resolve_endpoints(self.registry, "derp")


if __name__ == "__main__":
    unittest.main()
