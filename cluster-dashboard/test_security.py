import unittest

from security import authorize_api_request, validate_bind_configuration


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


if __name__ == "__main__":
    unittest.main()
