from src.security.isolated_key_owner import ProcessIsolatedKeyOwner
import copy

from src.clients.edge_client import EdgeClient
from src.optimization.gradient_optimizer import validate_compression
from src.clients.data_generator import generate_non_iid_data
from src.federated.fed_avg import FederatedAveraging
from src.federated.fhe_fed_avg import EncryptedFederatedAveraging
from src.federated.docker_worker_runner import DockerWorkerRunner
from src.evaluation.model_evaluator import ModelEvaluator


class FederatedCoordinator:
    def __init__(
        self,
        num_clients=3,
        aggregation_mode="plaintext",
        execution_backend="in_process",
        quantization_bits=None,
        keep_ratio=1.0
    ):
        if aggregation_mode not in ("plaintext", "encrypted"):
            raise ValueError(
                "aggregation_mode must be 'plaintext' or 'encrypted'."
            )

        if execution_backend not in ("in_process", "docker"):
            raise ValueError(
                "execution_backend must be 'in_process' or 'docker'."
            )

        if type(num_clients) is not int or num_clients < 1:
            raise ValueError(
                "Number of clients must be a positive integer."
            )

        if execution_backend == "docker" and num_clients < 3:
            raise ValueError(
                "Docker execution requires at least 3 clients."
            )

        validate_compression(
            quantization_bits, keep_ratio
        )

        self.quantization_bits = quantization_bits
        self.keep_ratio = keep_ratio

        self.aggregation_mode = aggregation_mode
        self.execution_backend = execution_backend

        self.clients = [
            EdgeClient(client_id=f"edge-{i+1:03d}")
            for i in range(num_clients)
        ]

        for client in self.clients:
            client.quantization_bits = quantization_bits
            client.keep_ratio = keep_ratio

        self.global_model = copy.deepcopy(self.clients[0].model)

        self.test_features, self.test_labels = (
            ModelEvaluator.create_test_data()
        )

        self.encrypted_aggregator = (
            EncryptedFederatedAveraging()
            if (
                aggregation_mode == "encrypted"
                and execution_backend == "in_process"
            )
            else None
        )

        self.docker_worker_runner = (
            DockerWorkerRunner(
                quantization_bits=quantization_bits,
                keep_ratio=keep_ratio
            )
            if execution_backend == "docker"
            else None
        )

    def run_round(self, round_number, epochs=3):
        if (
            self.aggregation_mode == "encrypted"
            and self.execution_backend == "docker"
        ):
            with ProcessIsolatedKeyOwner() as key_owner:
                aggregator = EncryptedFederatedAveraging(
                    key_owner=key_owner
                )

                return self._run_round(
                    round_number, epochs, aggregator
                )

        return self._run_round(
            round_number, epochs, self.encrypted_aggregator
        )

    def _run_round(
        self, round_number, epochs, encrypted_aggregator
    ):
        client_models = []
        sample_counts = []
        training_results = []
        encrypted_updates = []

        # Broadcast the current global model before local training.
        global_weights = self.global_model.state_dict()

        for client in self.clients:
            client.model.load_state_dict(global_weights)

        if self.execution_backend == "docker":
            for index, client in enumerate(self.clients):
                if self.aggregation_mode == "encrypted":
                    worker_result = self.docker_worker_runner.run_worker(
                        client_index=index,
                        global_state=global_weights,
                        epochs=epochs,
                        public_context=encrypted_aggregator.key_owner.export_public_context()
                    )

                    encrypted_updates.append(
                        worker_result["encrypted_update"]
                    )

                    sample_counts.append(worker_result["samples"])

                    training_results.append({
                        "client_id": worker_result["client_id"],
                        "samples": worker_result["samples"],
                        "epochs": worker_result["epochs"]
                    })

                    continue

                worker_result = self.docker_worker_runner.run_worker(
                    client_index=index,
                    global_state=global_weights,
                    epochs=epochs
                )

                client.model.load_state_dict(
                    worker_result["model_state"]
                )

                client_models.append(client.model)
                sample_counts.append(worker_result["samples"])

                training_results.append({
                    "client_id": worker_result["client_id"],
                    "samples": worker_result["samples"],
                    "average_loss": worker_result["average_loss"],
                    "epochs": worker_result["epochs"],
                    "class_0": worker_result["class_0"],
                    "class_1": worker_result["class_1"]
                })

        else:
            for index, client in enumerate(self.clients):
                features, labels = generate_non_iid_data(
                    num_samples=100,
                    input_size=10,
                    client_id=index
                )

                result = client.train(features, labels, epochs)

                client_models.append(client.model)
                sample_counts.append(result["samples"])
                training_results.append(result)

        if (
            self.aggregation_mode == "encrypted"
            and self.execution_backend == "docker"
        ):
            global_weights = encrypted_aggregator.aggregate_ciphertexts(
                encrypted_updates,
                sample_counts,
                global_weights
            )

        elif self.aggregation_mode == "encrypted":
            global_weights = encrypted_aggregator.aggregate(
                client_models, sample_counts
            )
        else:
            global_weights = FederatedAveraging.aggregate(
                client_models, sample_counts
            )

        self.global_model.load_state_dict(global_weights)

        for client in self.clients:
            client.model.load_state_dict(global_weights)

        evaluation = ModelEvaluator.evaluate(
            self.global_model,
            self.test_features,
            self.test_labels
        )

        return {
            "round": round_number,
            "aggregation_mode": self.aggregation_mode,
            "execution_backend": self.execution_backend,
            "participating_clients": len(self.clients),
            "total_samples": sum(sample_counts),
            "client_results": training_results,
            "evaluation": evaluation
        }


if __name__ == "__main__":
    coordinator = FederatedCoordinator(
        num_clients=3,
        aggregation_mode="plaintext",
        execution_backend="in_process"
    )

    print("FEDERATED LEARNING WITH GLOBAL EVALUATION")
    print("Aggregation mode:", coordinator.aggregation_mode)
    print("Execution backend:", coordinator.execution_backend)
    print("=" * 50)

    for round_number in range(1, 6):
        result = coordinator.run_round(round_number, epochs=3)
        evaluation = result["evaluation"]

        print(f"\nROUND {result['round']}")
        print("Clients:", result["participating_clients"])
        print("Training samples:", result["total_samples"])
        print("Test loss:", round(evaluation["test_loss"], 4))
        print("Global accuracy:", f"{evaluation['accuracy'] * 100:.2f}%")

    print("\nFIVE ROUNDS AND GLOBAL EVALUATION COMPLETED")
