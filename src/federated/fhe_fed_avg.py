import torch
from numbers import Integral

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

        if any(
            isinstance(count, bool)
            or not isinstance(count, Integral)
            or count <= 0
            for count in sample_counts
        ):
            raise ValueError(
                "Sample counts must be positive integers."
            )

        total_samples = sum(sample_counts)

        client_states = [
            model.state_dict() for model in client_models
        ]

        template = client_states[0]

        if not template:
            raise ValueError("Model state cannot be empty.")

        expected_parameters = sum(
            tensor.numel() for tensor in template.values()
        )

        for state in client_states:
            if list(state.keys()) != list(template.keys()):
                raise ValueError(
                    "Model parameter structures do not match."
                )

            for key, tensor in template.items():
                client_tensor = state[key]

                if client_tensor.shape != tensor.shape:
                    raise ValueError(
                        f"Tensor shape mismatch for parameter: {key}"
                    )

                if not torch.is_floating_point(tensor):
                    raise ValueError(
                        f"Only floating-point tensors are supported: {key}"
                    )

                if not torch.isfinite(client_tensor).all().item():
                    raise ValueError(
                        f"Non-finite values found in parameter: {key}"
                    )

        encrypted_updates = []

        for state, count in zip(client_states, sample_counts):
            flattened = torch.cat([
                state[key].detach().cpu().reshape(-1).float()
                for key in template
            ])

            weighted_update = flattened * (count / total_samples)

            encrypted_updates.append(
                self.fhe.encrypt_weights(weighted_update.tolist())
            )

        encrypted_sum = encrypted_updates[0]

        for update in encrypted_updates[1:]:
            encrypted_sum += update

        decrypted_weights = self.fhe.decrypt_weights(encrypted_sum)

        if len(decrypted_weights) != expected_parameters:
            raise ValueError(
                "Decrypted parameter count does not match model state."
            )

        result = {}
        offset = 0

        for key, tensor in template.items():
            parameter_count = tensor.numel()

            values = decrypted_weights[
                offset:offset + parameter_count
            ]

            result[key] = torch.tensor(
                values,
                dtype=tensor.dtype,
                device=tensor.device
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
