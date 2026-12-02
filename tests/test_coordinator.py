import unittest

from src.federated.coordinator import FederatedCoordinator


class TestFederatedCoordinator(unittest.TestCase):

    def test_plaintext_round(self):
        coordinator = FederatedCoordinator(
            num_clients=3,
            aggregation_mode="plaintext"
        )

        result = coordinator.run_round(1, epochs=1)

        self.assertEqual(result["aggregation_mode"], "plaintext")
        self.assertEqual(result["participating_clients"], 3)
        self.assertEqual(result["total_samples"], 300)
        self.assertIn("test_loss", result["evaluation"])
        self.assertIn("accuracy", result["evaluation"])

    def test_encrypted_round(self):
        coordinator = FederatedCoordinator(
            num_clients=3,
            aggregation_mode="encrypted"
        )

        result = coordinator.run_round(1, epochs=1)

        self.assertEqual(result["aggregation_mode"], "encrypted")
        self.assertEqual(result["participating_clients"], 3)
        self.assertEqual(result["total_samples"], 300)
        self.assertIn("test_loss", result["evaluation"])
        self.assertIn("accuracy", result["evaluation"])

    def test_invalid_aggregation_mode(self):
        with self.assertRaises(ValueError):
            FederatedCoordinator(aggregation_mode="invalid")


if __name__ == "__main__":
    unittest.main()
