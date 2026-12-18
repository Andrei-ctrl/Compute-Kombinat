import io
import unittest
from unittest import mock

from security import authorize_api_request, validate_bind_configuration, validate_tls_configuration


class DashboardSecurityTests(unittest.TestCase):
    def test_loopback_does_not_require_token(self):
        validate_bind_configuration("127.0.0.1", "")
        self.assertTrue(authorize_api_request("127.0.0.1", "", None))

    def test_non_loopback_requires_token(self):
        with self.assertRaises(ValueError):
            validate_bind_configuration("192.168.250.14", "")
        with self.assertRaises(ValueError):
            validate_bind_configuration("0.0.0.0", "change-me-before-start")
        validate_bind_configuration("192.168.250.14", "secret")
        self.assertFalse(authorize_api_request("192.168.250.14", "secret", "Bearer wrong"))
        self.assertTrue(authorize_api_request("192.168.250.14", "secret", "Bearer secret"))
        self.assertTrue(authorize_api_request("192.168.250.14", "secret", None, "compute_kombinat_session=secret"))

    def test_configured_lan_network_can_skip_token(self):
        self.assertTrue(
            authorize_api_request(
                "0.0.0.0", "secret", None, None, "192.168.250.42", "192.168.250.0/24"
            )
        )
        self.assertFalse(
            authorize_api_request(
                "0.0.0.0", "secret", None, None, "100.120.220.60", "192.168.250.0/24"
            )
        )

    def test_loopback_peer_can_skip_token_on_lan_bind(self):
        self.assertTrue(
            authorize_api_request(
                "0.0.0.0", "secret", None, None, "127.0.0.1", "192.168.250.0/24"
            )
        )

    def test_non_loopback_requires_complete_tls_pair(self):
        validate_tls_configuration("127.0.0.1", "", "")
        with self.assertRaises(ValueError):
            validate_tls_configuration("0.0.0.0", "/etc/cert.pem", "")
        validate_tls_configuration("192.168.250.14", "/etc/cert.pem", "/etc/key.pem")

    def test_https_origin_is_allowed_when_tls_is_configured(self):
        import server

        with (
            mock.patch.object(server, "TLS_CERT", "/etc/cert.pem"),
            mock.patch.object(server, "TLS_KEY", "/etc/key.pem"),
        ):
            self.assertTrue(server.origin_allowed("https://192.168.250.14:8787", "192.168.250.14:8787"))
            self.assertFalse(server.origin_allowed("http://192.168.250.14:8787", "192.168.250.14:8787"))

    def test_browser_session_post_parses_body_before_authentication(self):
        import server

        fake = type("FakeHandler", (), {})()
        fake.path = "/api/auth/session"
        fake.headers = {
            "Content-Length": "18",
            "Origin": "https://192.168.250.14:8787",
            "Host": "192.168.250.14:8787",
        }
        fake.client_address = ("192.168.250.42", 1234)
        fake.rfile = io.BytesIO(b'{"token":"wrong"}')
        fake._send = mock.Mock()
        with (
            mock.patch.object(server, "HOST", "0.0.0.0"),
            mock.patch.object(server, "AUTH_TOKEN", "secret"),
            mock.patch.object(server, "TRUSTED_NETWORKS", "192.168.250.0/24"),
            mock.patch.object(server, "TLS_CERT", "/etc/cert.pem"),
            mock.patch.object(server, "TLS_KEY", "/etc/key.pem"),
        ):
            server.Handler.do_POST(fake)
        fake._send.assert_called_once()
        self.assertEqual(fake._send.call_args.args[0], 200)


if __name__ == "__main__":
    unittest.main()
