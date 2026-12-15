import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.neural_network import EdgeNeuralNetwork
from src.optimization.gradient_optimizer import (
    optimize_gradients,
    validate_compression
)


class EdgeClient:
    def __init__(
        self,
        client_id,
        input_size=10,
        output_size=2,
        learning_rate=0.01,
        quantization_bits=None,
        keep_ratio=1.0
    ):
        validate_compression(
            quantization_bits, keep_ratio
        )

        self.quantization_bits = quantization_bits
        self.keep_ratio = keep_ratio
        self.client_id = client_id
        self.model = EdgeNeuralNetwork(input_size=input_size, output_size=output_size)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.CrossEntropyLoss()

    def train(self, features, labels, epochs=3):
        dataset = TensorDataset(features, labels)
        loader = DataLoader(dataset, batch_size=16, shuffle=True)

        self.model.train()
        total_loss = 0.0

        for _ in range(epochs):
            for batch_features, batch_labels in loader:
                self.optimizer.zero_grad()
                predictions = self.model(batch_features)
                loss = self.criterion(predictions, batch_labels)
                loss.backward()

                if (
                    self.quantization_bits is not None
                    or self.keep_ratio < 1.0
                ):
                    optimize_gradients(
                        self.model.parameters(),
                        bits=self.quantization_bits,
                        keep_ratio=self.keep_ratio
                    )
                self.optimizer.step()
                total_loss += loss.item()

        return {
            "client_id": self.client_id,
            "samples": len(dataset),
            "average_loss": total_loss / (epochs * len(loader))
        }


if __name__ == "__main__":
    client = EdgeClient(client_id="edge-001")

    local_features = torch.randn(100, 10)
    local_labels = torch.randint(0, 2, (100,))

    result = client.train(local_features, local_labels)

    print("Local training completed!")
    print(result)
