import unittest

import placement_evidence


class PlacementEvidenceTests(unittest.TestCase):
    def test_command_line_cannot_certify_runtime_even_with_device_flag(self):
        actual = {"source": "runtime_probe", "device_observed": True}
        self.assertEqual(placement_evidence.placement_verification(actual, True), "launch_verified")

    def test_split_only_log_is_not_runtime_verified(self):
        actual = placement_evidence.parse_actual_allocation(["tensor_split = 8,8"])
        self.assertEqual(placement_evidence.placement_verification(actual, True), "runtime_split_only")

    def test_health_only_evidence_is_not_runtime_verified(self):
        actual = {
            "source": "health_verified",
            "tensor_split": "8,8",
            "devices": [{"id": "RPC0", "layers": 8}, {"id": "RPC1", "layers": 8}],
        }
        self.assertEqual(placement_evidence.placement_verification(actual, True), "health_verified")

    def test_observed_devices_are_runtime_verified(self):
        actual = placement_evidence.parse_actual_allocation(
            ["tensor_split = 8,8", "assigning layers 0-7 to RPC0", "assigning layers 8-15 to RPC1"]
        )
        self.assertEqual(placement_evidence.placement_verification(actual, True), "runtime_verified")

    def test_device_identity_is_part_of_match(self):
        predicted = {"predicted_devices": [{"id": "RPC0", "layers": 4}]}
        actual = {"devices": [{"id": "RPC9", "layers": 4}]}
        self.assertFalse(placement_evidence.placement_match(predicted, actual))


if __name__ == "__main__":
    unittest.main()
