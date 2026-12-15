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


    def test_docker_round_uses_three_workers(self):
        coordinator = FederatedCoordinator(
            num_clients=3,
            aggregation_mode="plaintext",
            execution_backend="docker"
        )

        initial_state = {
            name: tensor.detach().clone()
            for name, tensor in coordinator.global_model.state_dict().items()
        }

        def fake_worker(client_index, global_state, epochs):
            return {
                "client_id": f"edge-{client_index:03d}",
                "samples": 100,
                "average_loss": 0.5 + client_index * 0.1,
                "epochs": epochs,
                "class_0": [100, 0, 49][client_index],
                "class_1": [0, 100, 51][client_index],
                "model_state": {
                    name: tensor.detach().clone()
                    for name, tensor in global_state.items()
                }
            }

        with patch.object(
            coordinator.docker_worker_runner,
            "run_worker",
            side_effect=fake_worker
        ) as worker:
            result = coordinator.run_round(1, epochs=2)

        self.assertEqual(worker.call_count, 3)
        self.assertEqual(result["execution_backend"], "docker")
        self.assertEqual(result["aggregation_mode"], "plaintext")
        self.assertEqual(result["participating_clients"], 3)
        self.assertEqual(result["total_samples"], 300)
        self.assertEqual(len(result["client_results"]), 3)

        self.assertEqual(
            [item["class_0"] for item in result["client_results"]],
            [100, 0, 49]
        )
        self.assertEqual(
            [item["class_1"] for item in result["client_results"]],
            [0, 100, 51]
        )

        for name, tensor in initial_state.items():
            difference = (
                coordinator.global_model.state_dict()[name] - tensor
            ).abs().max().item()

            self.assertLessEqual(
                difference,
                1e-6,
                f"Unexpected model-weight difference for {name}: {difference}"
            )
    def test_encrypted_docker_round(self):
        import torch

        coordinator = FederatedCoordinator(
            num_clients=3,
            aggregation_mode="encrypted",
            execution_backend="docker"
        )

        def fake_worker(
            client_index, global_state, epochs, public_context
        ):
            from src.security.fhe_encryption import FHEPublicKeyClient

            samples = 100 * (client_index + 1)
            parameters = sum(
                tensor.numel()
                for tensor in global_state.values()
            )

            encryptor = FHEPublicKeyClient(public_context)

            ciphertext = encryptor.encrypt_weights(
                [float(samples * (client_index + 1))] * parameters
            )

            return {
                "client_id": f"edge-{client_index:03d}",
                "samples": samples,
                "epochs": epochs,
                "encrypted_update": ciphertext
            }

        with patch.object(
            coordinator.docker_worker_runner,
            "run_worker",
            side_effect=fake_worker
        ) as worker:
            result = coordinator.run_round(1, epochs=1)

        self.assertEqual(worker.call_count, 3)
        self.assertEqual(result["aggregation_mode"], "encrypted")
        self.assertEqual(result["execution_backend"], "docker")
        self.assertEqual(result["total_samples"], 600)

        for item in result["client_results"]:
            self.assertNotIn("model_state", item)
            self.assertNotIn("encrypted_update", item)

        expected = 1400.0 / 600.0

        for tensor in coordinator.global_model.state_dict().values():
            self.assertTrue(
                torch.allclose(
                    tensor,
                    torch.full_like(tensor, expected),
                    atol=1e-5,
                    rtol=1e-5
                )
            )

    def test_docker_backend_requires_at_least_three_clients(self):
        with self.assertRaises(ValueError):
            FederatedCoordinator(
                num_clients=2,
                execution_backend="docker"
            )

    def test_docker_round_with_100_clients(self):
        coordinator = FederatedCoordinator(
            num_clients=100,
            aggregation_mode="plaintext",
            execution_backend="docker"
        )

        def fake_worker(client_index, global_state, epochs):
            return {
                "client_id": f"edge-{client_index:03d}",
                "samples": 100,
                "average_loss": 0.5,
                "epochs": epochs,
                "class_0": 50,
                "class_1": 50,
                "model_state": {
                    name: tensor.detach().clone()
                    for name, tensor in global_state.items()
                }
            }

        with patch.object(
            coordinator.docker_worker_runner,
            "run_worker",
            side_effect=fake_worker
        ) as worker:
            result = coordinator.run_round(1, epochs=1)

        self.assertEqual(worker.call_count, 100)
        self.assertEqual(result["participating_clients"], 100)
        self.assertEqual(result["total_samples"], 10000)

        ids = [
            item["client_id"]
            for item in result["client_results"]
        ]

        self.assertEqual(len(set(ids)), 100)


    def test_invalid_client_counts(self):
        for value in (0, -1, True, 2.5):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    FederatedCoordinator(num_clients=value)


    def test_invalid_execution_backend(self):
        with self.assertRaises(ValueError):
            FederatedCoordinator(
                execution_backend="invalid"
            )


if __name__ == "__main__":
    unittest.main()
