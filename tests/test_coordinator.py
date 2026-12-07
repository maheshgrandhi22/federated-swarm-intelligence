import unittest
from unittest.mock import patch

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

    def test_global_model_is_broadcast_before_local_training(self):
        coordinator = FederatedCoordinator(
            num_clients=3,
            aggregation_mode="plaintext"
        )

        expected_weights = {
            name: tensor.detach().clone()
            for name, tensor in coordinator.global_model.state_dict().items()
        }

        captured_states = []
        patchers = []

        for client in coordinator.clients:
            original_train = client.train

            def capture_and_train(
                *args,
                _train=original_train,
                _client=client,
                **kwargs
            ):
                captured_states.append({
                    name: tensor.detach().clone()
                    for name, tensor in _client.model.state_dict().items()
                })
                return _train(*args, **kwargs)

            patcher = patch.object(
                client,
                "train",
                side_effect=capture_and_train
            )
            patcher.start()
            patchers.append(patcher)

        try:
            coordinator.run_round(1, epochs=1)
        finally:
            for patcher in patchers:
                patcher.stop()

        self.assertEqual(len(captured_states), 3)

        for client_state in captured_states:
            for name, expected_tensor in expected_weights.items():
                self.assertTrue(
                    (client_state[name] == expected_tensor).all().item(),
                    f"Client did not receive initial global weights for {name}"
                )

    def test_invalid_aggregation_mode(self):
        with self.assertRaises(ValueError):
            FederatedCoordinator(aggregation_mode="invalid")


if __name__ == "__main__":
    unittest.main()
