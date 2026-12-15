import torch
from numbers import Integral

from src.security.fhe_encryption import (
    FHEKeyOwner,
    FHEPublicKeyClient,
    FHECiphertextAggregator
)


class EncryptedFederatedAveraging:
    """
    Orchestrates sample-weighted encrypted FedAvg.

    Cryptographic responsibilities are delegated to separate components:
    - FHEPublicKeyClient encrypts weighted updates.
    - FHECiphertextAggregator adds ciphertexts.
    - FHEKeyOwner decrypts the final aggregate.

    This is component-level separation within one Python process.
    """

    def __init__(self, key_owner=None):
        self.key_owner = (
            key_owner if key_owner is not None else FHEKeyOwner()
        )

        public_context = self.key_owner.export_public_context()

        self.client = FHEPublicKeyClient(public_context)
        self.ciphertext_aggregator = FHECiphertextAggregator(
            public_context
        )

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
                self.client.encrypt_weights(
                    weighted_update.tolist()
                )
            )

        encrypted_sum = self.ciphertext_aggregator.aggregate(
            encrypted_updates
        )

        decrypted_weights = self.key_owner.decrypt_weights(
            encrypted_sum
        )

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


    def aggregate_ciphertexts(
        self, encrypted_updates, sample_counts, template
    ):
        if not encrypted_updates:
            raise ValueError("No encrypted updates provided.")

        if len(encrypted_updates) != len(sample_counts):
            raise ValueError("Updates and sample counts must match.")

        if any(
            isinstance(count, bool)
            or not isinstance(count, Integral)
            or count <= 0
            for count in sample_counts
        ):
            raise ValueError("Invalid sample counts.")

        if not template:
            raise ValueError("Empty model template.")

        encrypted_average = (
            self.ciphertext_aggregator.average_weighted(
                encrypted_updates,
                int(sum(sample_counts))
            )
        )

        values = self.key_owner.decrypt_weights(
            encrypted_average
        )

        expected = sum(
            tensor.numel() for tensor in template.values()
        )

        if len(values) != expected:
            raise ValueError("Incorrect decrypted parameter count.")

        result = {}
        offset = 0

        for name, tensor in template.items():
            count = tensor.numel()

            parameter = torch.tensor(
                values[offset:offset + count],
                dtype=tensor.dtype,
                device=tensor.device
            ).reshape(tensor.shape)

            if not torch.isfinite(parameter).all().item():
                raise ValueError("Non-finite aggregated parameters.")

            result[name] = parameter
            offset += count

        return result


if __name__ == "__main__":
    from src.models.neural_network import EdgeNeuralNetwork
    from src.federated.fed_avg import FederatedAveraging

    torch.manual_seed(42)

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

    print("SEPARATED-COMPONENT ENCRYPTED FEDAVG TEST")
    print("Participating clients:", len(clients))
    print("Total samples:", sum(sample_counts))
    print("Model parameters:", sum(
        tensor.numel() for tensor in encrypted_result.values()
    ))
    print(
        "Client has secret key:",
        encrypted_aggregator.client._context.has_secret_key()
    )
    print(
        "Ciphertext aggregator has secret key:",
        encrypted_aggregator.ciphertext_aggregator._context.has_secret_key()
    )
    print("Encrypted aggregation completed:", True)
    print("Maximum parameter difference:", max(differences))
