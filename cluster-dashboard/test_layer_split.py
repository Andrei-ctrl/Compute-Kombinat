import unittest

from layer_split import (
    InsufficientCapacity,
    resource_weight,
    usable_mib,
    with_shares,
)


def _device(endpoint, total, free, ident="RPC0"):
    return {
        "id": ident,
        "endpoint": endpoint,
        "total_mib": total,
        "free_mib": free,
    }


class LayerSplitTests(unittest.TestCase):
    def test_zero_free_memory_is_not_treated_as_total(self):
        self.assertEqual(usable_mib(0, 16000), 0)
        self.assertEqual(resource_weight("extra-cpu", 0, 16000), 0)

    def test_exhausted_device_receives_no_share(self):
        devices = with_shares(
            [
                _device("10.0.0.8:50052", 32000, 0, "A"),
                _device("10.0.0.9:50052", 8000, 4000, "B"),
            ],
            1000,
        )
        endpoints = [device["endpoint"] for device in devices]
        self.assertNotIn("10.0.0.8:50052", endpoints)
        self.assertGreater(devices[0]["share"], 0.99)

    def test_oversized_model_is_rejected(self):
        with self.assertRaises(InsufficientCapacity):
            with_shares([_device("10.1.0.1:1", 16000, 2000)], 5000)

    def test_share_follows_free_memory_not_total(self):
        devices = with_shares(
            [
                _device("10.2.0.1:1", 64000, 1024, "A"),
                _device("10.2.0.2:1", 8000, 900, "B"),
            ],
            800,
        )
        by_endpoint = {device["endpoint"]: device for device in devices}
        big = by_endpoint["10.2.0.1:1"]
        self.assertLess(big["share"], 0.75)
        self.assertGreater(big["share"], 0.5)
        self.assertLessEqual(big["share"], big["usable_mib"] / 800 + 1e-6)


if __name__ == "__main__":
    unittest.main()
