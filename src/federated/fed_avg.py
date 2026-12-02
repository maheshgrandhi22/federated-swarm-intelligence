import copy
import torch


class FederatedAveraging:
    """
    Implements sample-weighted Federated Averaging (FedAvg).
    """

    @staticmethod
    def aggregate(client_models, sample_counts):
        if not client_models:
            raise ValueError("No client models provided.")

        if len(client_models) != len(sample_counts):
            raise ValueError("Models and sample counts must match.")

        if any(count <= 0 for count in sample_counts):
            raise ValueError("Sample counts must be positive.")

        total_samples = sum(sample_counts)
        global_state = copy.deepcopy(client_models[0].state_dict())

        for key in global_state:
            global_state[key] = sum(
                model.state_dict()[key] * (count / total_samples)
                for model, count in zip(client_models, sample_counts)
            )

        return global_state


if __name__ == "__main__":
    from src.models.neural_network import EdgeNeuralNetwork

    clients = [
        EdgeNeuralNetwork(),
        EdgeNeuralNetwork(),
        EdgeNeuralNetwork()
    ]

    sample_counts = [100, 200, 150]

    global_weights = FederatedAveraging.aggregate(
        clients, sample_counts
    )

    print("Federated averaging completed!")
    print("Participating clients:", len(clients))
    print("Total samples:", sum(sample_counts))
    print("Global model parameters:", len(global_weights))
