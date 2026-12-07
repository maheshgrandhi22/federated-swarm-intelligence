import unittest
import torch

from src.federated.model_protocol import (
    encode_state_dict,
    decode_state_dict
)


class TestModelProtocol(unittest.TestCase):

    def setUp(self):
        self.state = {
            "weight": torch.randn(4, 3),
            "bias": torch.randn(4)
        }

    def test_encode_decode_round_trip(self):
        encoded = encode_state_dict(self.state)
        decoded = decode_state_dict(encoded, self.state)

        for key in self.state:
            self.assertTrue(
                torch.allclose(self.state[key], decoded[key])
            )

    def test_rejects_wrong_parameter_names(self):
        payload = encode_state_dict(self.state)
        payload["tensors"].pop("bias")

        with self.assertRaises(ValueError):
            decode_state_dict(payload, self.state)

    def test_rejects_wrong_protocol_version(self):
        payload = encode_state_dict(self.state)
        payload["protocol_version"] = 999

        with self.assertRaises(ValueError):
            decode_state_dict(payload, self.state)

    def test_rejects_non_finite_weights(self):
        invalid = {
            "weight": torch.tensor([float("nan")]),
            "bias": torch.tensor([1.0])
        }

        with self.assertRaises(ValueError):
            encode_state_dict(invalid)


if __name__ == "__main__":
    unittest.main()
