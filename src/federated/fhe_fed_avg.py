import torch

from src.security.fhe_encryption import FHEEncryption


class EncryptedFederatedAveraging:
    """
    Sample-weighted aggregation of encrypted model parameters.
    """

    def __init__(self):
        self.fhe = FHEEncryption()

    def aggregate(self, client_models, sample_counts):
        if not client_models:
            raise ValueError("No client models provided.")

        if len(client_models) != len(sample_counts):
            raise ValueError("Models and sample counts must match.")

        if any(count <= 0 for count in sample_counts):
            raise ValueError("Sample counts must be positive.")

        total_samples = sum(sample_counts)
        template = client_models[0].state_dict()

        encrypted_updates = []

        for model, count in zip(client_models, sample_counts):
            state = model.state_dict()

            if list(state.keys()) != list(template.keys()):
                raise ValueError("Model parameter structures do not match.")

            flattened = torch.cat([
                state[key].detach().cpu().reshape(-1).float()
                for key in template
            ])

            weighted_update = flattened * (count / total_samples)

            encrypted_update = self.fhe.encrypt_weights(
                weighted_update.tolist()
            )

            encrypted_updates.append(encrypted_update)

        encrypted_sum = encrypted_updates[0]

        for update in encrypted_updates[1:]:
            encrypted_sum += update

        decrypted_weights = self.fhe.decrypt_weights(encrypted_sum)

        result = {}
        offset = 0

        for key, tensor in template.items():
            parameter_count = tensor.numel()

            values = decrypted_weights[
                offset:offset + parameter_count
            ]

            result[key] = torch.tensor(
                values,
                dtype=tensor.dtype
            ).reshape(tensor.shape)

            offset += parameter_count

        return result


if __name__ == "__main__":
    from src.models.neural_network import EdgeNeuralNetwork
    from src.federated.fed_avg import FederatedAveraging

    clients = [
        EdgeNeuralNetwork(),
        EdgeNeuralNetwork(),
        EdgeNeuralNetwork()
    ]

    sample_counts = [100, 200, 150]

    encrypted_aggregator = EncryptedFederatedAveraging()

    encrypted_result = encrypted_aggregator.aggregate(
        clients, sample_counts
    )

    plaintext_result = FederatedAveraging.aggregate(
        clients, sample_counts
    )

    differences = [
        torch.max(torch.abs(
            encrypted_result[key] - plaintext_result[key]
        )).item()
        for key in plaintext_result
    ]

    print("ENCRYPTED MODEL WEIGHT AGGREGATION TEST")
    print("Participating clients:", len(clients))
    print("Total samples:", sum(sample_counts))
    print("Model parameters:", sum(
        tensor.numel() for tensor in encrypted_result.values()
    ))
    print("Encrypted aggregation completed:", True)
    print("Maximum parameter difference:", max(differences))
    print("MODEL WEIGHT TEST COMPLETED")
