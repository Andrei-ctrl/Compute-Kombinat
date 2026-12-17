import unittest
from unittest.mock import patch

import lan_network_audit as audit


class LanNetworkAuditTests(unittest.TestCase):
    def test_parse_pair(self):
        self.assertEqual(
            audit.parse_pair("server=192.168.250.14:50053,100.120.220.60:50053"),
            {"device_id": "server", "lan": "192.168.250.14:50053", "tailscale": "100.120.220.60:50053"},
        )

    def test_invalid_endpoint_rejected(self):
        with self.assertRaises(ValueError):
            audit.parse_endpoint("192.168.250.14")

    @patch("lan_network_audit.socket.socket")
    def test_tcp_sample_records_success(self, socket_factory):
        client = socket_factory.return_value
        result = audit.tcp_sample("127.0.0.1:50052", samples=2, timeout_s=0.1)
        self.assertEqual(result["successes"], 2)
        self.assertEqual(result["failures"], 0)
        self.assertEqual(client.connect.call_count, 2)


if __name__ == "__main__":
    unittest.main()
