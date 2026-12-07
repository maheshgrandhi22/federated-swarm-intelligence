import copy

from src.clients.edge_client import EdgeClient
from src.clients.data_generator import generate_non_iid_data
from src.federated.fed_avg import FederatedAveraging
from src.federated.fhe_fed_avg import EncryptedFederatedAveraging
from src.evaluation.model_evaluator import ModelEvaluator


class FederatedCoordinator:
    def __init__(self, num_clients=3, aggregation_mode="plaintext"):
        if aggregation_mode not in ("plaintext", "encrypted"):
            raise ValueError(
                "aggregation_mode must be 'plaintext' or 'encrypted'."
            )

        self.aggregation_mode = aggregation_mode

        self.clients = [
            EdgeClient(client_id=f"edge-{i+1:03d}")
            for i in range(num_clients)
        ]

        self.global_model = copy.deepcopy(self.clients[0].model)

        self.test_features, self.test_labels = (
            ModelEvaluator.create_test_data()
        )

        self.encrypted_aggregator = (
            EncryptedFederatedAveraging()
            if aggregation_mode == "encrypted"
            else None
        )

    def run_round(self, round_number, epochs=3):
        client_models = []
        sample_counts = []
        training_results = []

        # Broadcast the current global model before local training.
        global_weights = self.global_model.state_dict()

        for client in self.clients:
            client.model.load_state_dict(global_weights)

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

        if self.aggregation_mode == "encrypted":
            global_weights = self.encrypted_aggregator.aggregate(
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
            "participating_clients": len(self.clients),
            "total_samples": sum(sample_counts),
            "client_results": training_results,
            "evaluation": evaluation
        }


if __name__ == "__main__":
    coordinator = FederatedCoordinator(
        num_clients=3,
        aggregation_mode="plaintext"
    )

    print("FEDERATED LEARNING WITH GLOBAL EVALUATION")
    print("Aggregation mode:", coordinator.aggregation_mode)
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
