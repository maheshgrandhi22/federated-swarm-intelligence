import io
import json
import math
import os
import subprocess
import unittest
from unittest.mock import patch

import torch

from src.clients import docker_worker
from src.clients.edge_client import EdgeClient
from src.federated.coordinator import FederatedCoordinator
from src.federated.docker_worker_runner import DockerWorkerRunner
from src.federated.model_protocol import encode_state_dict
from src.optimization.gradient_optimizer import optimize_gradients


class TestOptimizationIntegration(unittest.TestCase):

    def test_optimized_federated_round(self):
        coordinator = FederatedCoordinator(
            num_clients=3,
            quantization_bits=8,
            keep_ratio=0.5
        )

        with patch(
            "src.clients.edge_client.optimize_gradients",
            wraps=optimize_gradients
        ) as optimizer:
            result = coordinator.run_round(1, epochs=1)

        self.assertGreater(optimizer.call_count, 0)
        self.assertEqual(result["participating_clients"], 3)
        self.assertEqual(result["total_samples"], 300)

        self.assertTrue(
            math.isfinite(result["evaluation"]["test_loss"])
        )

    def test_runner_transmits_optimization_settings(self):
        runner = DockerWorkerRunner(
            quantization_bits=8,
            keep_ratio=0.5
        )

        client = EdgeClient("test")

        response = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout="{}",
            stderr=""
        )

        with patch(
            "src.federated.docker_worker_runner.subprocess.run",
            return_value=response
        ) as process:

            with self.assertRaises(ValueError):
                runner.run_worker(
                    client_index=0,
                    global_state=client.model.state_dict(),
                    epochs=1
                )

        request = json.loads(
            process.call_args.kwargs["input"]
        )

        self.assertEqual(request["quantization_bits"], 8)
        self.assertEqual(request["keep_ratio"], 0.5)

    def test_worker_applies_optimization_settings(self):
        client = EdgeClient("test")

        request = {
            "protocol_version": 1,
            "epochs": 1,
            "global_state": encode_state_dict(
                client.model.state_dict()
            ),
            "quantization_bits": 8,
            "keep_ratio": 0.5
        }

        output = io.StringIO()

        with patch.dict(
            os.environ,
            {"CLIENT_ID": "0", "LOCAL_EPOCHS": "1"}
        ), patch(
            "sys.stdin",
            io.StringIO(json.dumps(request))
        ), patch(
            "sys.stdout",
            output
        ), patch(
            "src.clients.edge_client.optimize_gradients",
            wraps=optimize_gradients
        ) as optimizer:

            docker_worker.main()

        self.assertGreater(optimizer.call_count, 0)

        response = json.loads(output.getvalue())
        self.assertEqual(response["samples"], 100)


if __name__ == "__main__":
    unittest.main()
