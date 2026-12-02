import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.neural_network import EdgeNeuralNetwork


class EdgeClient:
    def __init__(self, client_id, input_size=10, output_size=2, learning_rate=0.01):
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
