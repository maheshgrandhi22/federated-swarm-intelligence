import unittest
from unittest.mock import patch

import torch
from torch import nn

from src.federated.fed_avg import FederatedAveraging
from src.federated.fhe_fed_avg import EncryptedFederatedAveraging
from src.models.neural_network import EdgeNeuralNetwork


class DifferentStructureModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(10, 2)


class DifferentShapeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(10, 3)


class TestEncryptedFederatedAveraging(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.aggregator = EncryptedFederatedAveraging()

    def test_encrypted_result_matches_plaintext(self):
        torch.manual_seed(42)

        clients = [
            EdgeNeuralNetwork(),
            EdgeNeuralNetwork(),
            EdgeNeuralNetwork()
        ]

        sample_counts = [100, 200, 150]

        encrypted_result = self.aggregator.aggregate(
            clients, sample_counts
        )

        plaintext_result = FederatedAveraging.aggregate(
            clients, sample_counts
        )

        for key in plaintext_result:
            torch.testing.assert_close(
                encrypted_result[key],
                plaintext_result[key],
                rtol=1e-5,
                atol=1e-5
            )

    def test_empty_client_list(self):
        with self.assertRaises(ValueError):
            self.aggregator.aggregate([], [])

    def test_mismatched_sample_counts(self):
        clients = [EdgeNeuralNetwork(), EdgeNeuralNetwork()]

        with self.assertRaises(ValueError):
            self.aggregator.aggregate(clients, [100])

    def test_nonpositive_sample_count(self):
        clients = [EdgeNeuralNetwork(), EdgeNeuralNetwork()]

        with self.assertRaises(ValueError):
            self.aggregator.aggregate(clients, [100, 0])

    def test_negative_sample_count(self):
        clients = [EdgeNeuralNetwork(), EdgeNeuralNetwork()]

        with self.assertRaises(ValueError):
            self.aggregator.aggregate(clients, [100, -10])

    def test_different_parameter_structures(self):
        clients = [
            EdgeNeuralNetwork(),
            DifferentStructureModel()
        ]

        with self.assertRaises(ValueError):
            self.aggregator.aggregate(clients, [100, 100])

    def test_different_tensor_shapes(self):
        clients = [
            DifferentStructureModel(),
            DifferentShapeModel()
        ]

        with self.assertRaises(ValueError):
            self.aggregator.aggregate(clients, [100, 100])

    def test_non_finite_model_weights(self):
        model = EdgeNeuralNetwork()

        with torch.no_grad():
            first_parameter = next(model.parameters())
            first_parameter.fill_(float("nan"))

        with self.assertRaises(ValueError):
            self.aggregator.aggregate([model], [100])

    def test_incorrect_decrypted_weight_count(self):
        clients = [EdgeNeuralNetwork()]

        with patch.object(
            self.aggregator.key_owner,
            "decrypt_weights",
            return_value=[0.0]
        ):
            with self.assertRaises(ValueError):
                self.aggregator.aggregate(clients, [100])

    def test_fractional_sample_count(self):
        clients = [EdgeNeuralNetwork(), EdgeNeuralNetwork()]

        with self.assertRaises(ValueError):
            self.aggregator.aggregate(clients, [100, 50.5])

    def test_nan_sample_count(self):
        clients = [EdgeNeuralNetwork(), EdgeNeuralNetwork()]

        with self.assertRaises(ValueError):
            self.aggregator.aggregate(clients, [100, float("nan")])

    def test_infinite_sample_count(self):
        clients = [EdgeNeuralNetwork(), EdgeNeuralNetwork()]

        with self.assertRaises(ValueError):
            self.aggregator.aggregate(clients, [100, float("inf")])

    def test_boolean_sample_count(self):
        clients = [EdgeNeuralNetwork(), EdgeNeuralNetwork()]

        with self.assertRaises(ValueError):
            self.aggregator.aggregate(clients, [100, True])


    def test_client_and_aggregator_have_no_secret_key(self):
        self.assertFalse(
            self.aggregator.client._context.has_secret_key()
        )
        self.assertFalse(
            self.aggregator.ciphertext_aggregator._context.has_secret_key()
        )

    def test_ciphertext_aggregator_has_no_decryption_method(self):
        self.assertFalse(
            hasattr(self.aggregator.ciphertext_aggregator, "decrypt_weights")
        )

    def test_client_returns_serialized_ciphertext(self):
        encrypted = self.aggregator.client.encrypt_weights(
            [0.25, 0.5, 0.75]
        )

        self.assertIsInstance(encrypted, bytes)

    def test_key_owner_decrypts_aggregated_ciphertext(self):
        updates = [
            self.aggregator.client.encrypt_weights([0.2, 0.4]),
            self.aggregator.client.encrypt_weights([0.4, 0.6]),
        ]

        encrypted_sum = self.aggregator.ciphertext_aggregator.aggregate(
            updates
        )

        decrypted = self.aggregator.key_owner.decrypt_weights(
            encrypted_sum
        )

        self.assertAlmostEqual(decrypted[0], 0.6, places=4)
        self.assertAlmostEqual(decrypted[1], 1.0, places=4)

if __name__ == "__main__":
    unittest.main()
