import unittest

from mobile_worker import MobileSnapshot, classify


class MobileWorkerLifecycleTests(unittest.TestCase):
    def test_ready_requires_network_and_resource_headroom(self):
        result = classify(MobileSnapshot("android", memory_available_mib=5000, memory_required_mib=4000))
        self.assertEqual(result["state"], "ready")
        self.assertTrue(result["inference_candidate"])
        self.assertTrue(result["qualification_required"])

    def test_ios_background_is_standby(self):
        result = classify(MobileSnapshot("ios", foreground=False, screen_on=False))
        self.assertEqual(result["state"], "standby")
        self.assertFalse(result["inference_candidate"])

    def test_thermal_memory_and_network_fail_closed(self):
        self.assertEqual(classify(MobileSnapshot("android", thermal_c=80, thermal_limit_c=80))["state"], "thermal_limit")
        self.assertEqual(classify(MobileSnapshot("android", memory_available_mib=100, memory_required_mib=200))["state"], "memory_pressure")
        self.assertEqual(classify(MobileSnapshot("android", network_reachable=False))["state"], "offline")


if __name__ == "__main__":
    unittest.main()
