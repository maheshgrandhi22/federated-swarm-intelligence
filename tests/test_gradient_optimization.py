import unittest
from unittest.mock import patch

import torch

from src.optimization.quantization import quantize_gradient
from src.optimization.sparsification import sparsify_gradient
from src.optimization.gradient_optimizer import optimize_gradients
from src.clients.edge_client import EdgeClient


class TestGradientOptimization(unittest.TestCase):

    def test_quantization_error(self):
        gradient = torch.linspace(-1, 1, 100)

        result = quantize_gradient(gradient, bits=8)

        error = (gradient - result).abs().max().item()

        self.assertLessEqual(error, 1 / 254 + 1e-6)
        self.assertEqual(result.shape, gradient.shape)

    def test_zero_gradient(self):
        gradient = torch.zeros(10)

        result = quantize_gradient(gradient)

        self.assertTrue(torch.equal(result, gradient))

    def test_invalid_quantization(self):
        with self.assertRaises(ValueError):
            quantize_gradient(torch.ones(4), bits=1)

        with self.assertRaises(ValueError):
            quantize_gradient(torch.tensor([float("nan")]))

    def test_topk_sparsification(self):
        gradient = torch.tensor([1., -4., 2., 3.])

        result = sparsify_gradient(
            gradient, keep_ratio=0.5
        )

        expected = torch.tensor([0., -4., 0., 3.])

        self.assertTrue(torch.equal(result, expected))

    def test_invalid_sparsification_ratio(self):
        for ratio in (0, -1, 1.5, float("nan"), True):
            with self.subTest(ratio=ratio):
                with self.assertRaises(ValueError):
                    sparsify_gradient(torch.ones(4), ratio)

    def test_combined_gradient_optimization(self):
        parameter = torch.nn.Parameter(torch.ones(8))

        parameter.grad = torch.linspace(-1, 1, 8)

        optimize_gradients(
            [parameter],
            bits=8,
            keep_ratio=0.5
        )

        self.assertEqual(
            torch.count_nonzero(parameter.grad).item(),
            4
        )

        self.assertTrue(
            torch.isfinite(parameter.grad).all().item()
        )

    def test_optimized_local_training(self):
        torch.manual_seed(42)

        client = EdgeClient(
            client_id="test-client",
            quantization_bits=8,
            keep_ratio=0.5
        )

        features = torch.randn(32, 10)
        labels = torch.randint(0, 2, (32,))

        with patch(
            "src.clients.edge_client.optimize_gradients",
            wraps=optimize_gradients
        ) as optimizer:

            result = client.train(
                features, labels, epochs=1
            )

        self.assertGreater(optimizer.call_count, 0)
        self.assertEqual(result["samples"], 32)

        for parameter in client.model.parameters():
            self.assertTrue(
                torch.isfinite(parameter).all().item()
            )


if __name__ == "__main__":
    unittest.main()
