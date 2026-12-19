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


class MobileWorkerTelemetryBoundaryTests(unittest.TestCase):
    def test_reachable_mobile_without_memory_telemetry_is_candidate_only(self):
        result = classify(MobileSnapshot("android", network_reachable=True))
        self.assertEqual(result["state"], "ready")
        self.assertTrue(result["inference_candidate"])
        self.assertTrue(result["qualification_required"])
        for key in ("memory_available_mib", "memory_total_mib", "vram_available_mib",
                    "vram_total_mib", "allocatable_mib", "deployable"):
            self.assertNotIn(key, result)

    def test_explicit_memory_telemetry_controls_headroom_without_inventing_values(self):
        clear = classify(MobileSnapshot("android", memory_available_mib=3500,
                                        memory_required_mib=3000))
        self.assertEqual(clear["state"], "ready")
        self.assertTrue(clear["qualification_required"])
        pressure = classify(MobileSnapshot("android", memory_available_mib=1000,
                                           memory_required_mib=3000))
        self.assertEqual(pressure["state"], "memory_pressure")
        self.assertFalse(pressure["inference_candidate"])
        self.assertTrue(pressure["qualification_required"])
        self.assertNotIn("memory_available_mib", pressure)
        self.assertNotIn("vram_available_mib", pressure)


if __name__ == "__main__":
    unittest.main()
