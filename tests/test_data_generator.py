import unittest
import torch

from src.clients.data_generator import generate_non_iid_data


class TestNonIIDDataGenerator(unittest.TestCase):

    def test_client_class_distributions_are_different(self):
        _, labels_0 = generate_non_iid_data(client_id=0)
        _, labels_1 = generate_non_iid_data(client_id=1)
        _, labels_2 = generate_non_iid_data(client_id=2)

        self.assertTrue(torch.all(labels_0 == 0))
        self.assertTrue(torch.all(labels_1 == 1))

        self.assertGreater((labels_2 == 0).sum().item(), 0)
        self.assertGreater((labels_2 == 1).sum().item(), 0)

    def test_data_generation_is_reproducible(self):
        features_a, labels_a = generate_non_iid_data(client_id=2)
        features_b, labels_b = generate_non_iid_data(client_id=2)

        self.assertTrue(torch.equal(features_a, features_b))
        self.assertTrue(torch.equal(labels_a, labels_b))

    def test_different_clients_receive_different_features(self):
        features_0, _ = generate_non_iid_data(client_id=0)
        features_1, _ = generate_non_iid_data(client_id=1)

        self.assertFalse(torch.equal(features_0, features_1))


if __name__ == "__main__":
    unittest.main()
