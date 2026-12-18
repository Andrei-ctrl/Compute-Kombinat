import unittest

from linux_coordinator_canary import validate_runtime_state


class LinuxCoordinatorCanaryTests(unittest.TestCase):
    def test_requires_runtime_verified_placement(self):
        ok, reasons = validate_runtime_state({"llama": {"running": True, "ready": True, "healthy": True}})
        self.assertFalse(ok)
        self.assertIn("placement_verification is not runtime_verified", reasons)

    def test_accepts_matching_runtime_state(self):
        ok, reasons = validate_runtime_state(
            {
                "llama": {
                    "running": True,
                    "ready": True,
                    "healthy": True,
                    "placement_verification": "runtime_verified",
                    "placement_match": True,
                    "rpc": "127.0.0.1:50052,192.168.250.14:50053",
                    "actual_allocation": {"devices": [{"id": "RPC0"}, {"id": "RPC1"}]},
                }
            },
            expected_rpc="127.0.0.1:50052,192.168.250.14:50053",
            expected_devices="RPC0,RPC1",
        )
        self.assertTrue(ok, reasons)

    def test_missing_actual_allocation_is_reported_not_crashed(self):
        ok, reasons = validate_runtime_state(
            {
                "llama": {
                    "running": True,
                    "ready": False,
                    "healthy": False,
                    "placement_verification": "unavailable",
                    "placement_match": None,
                    "actual_allocation": None,
                }
            },
            expected_devices="RPC0,RPC1",
        )
        self.assertFalse(ok)
        self.assertTrue(any("coordinator" in reason for reason in reasons))


if __name__ == "__main__":
    unittest.main()
