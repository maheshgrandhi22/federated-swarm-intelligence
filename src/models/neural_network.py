import torch
import torch.nn as nn


class EdgeNeuralNetwork(nn.Module):
    """
    Neural network used by individual federated edge clients.
    """

    def __init__(self, input_size=10, hidden_size=32, output_size=2):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size)
        )

    def forward(self, x):
        return self.network(x)


if __name__ == "__main__":
    model = EdgeNeuralNetwork()

    sample_data = torch.randn(5, 10)
    predictions = model(sample_data)

    print("Model created successfully!")
    print("Input shape:", sample_data.shape)
    print("Output shape:", predictions.shape)
    print("Total parameters:", sum(p.numel() for p in model.parameters()))
