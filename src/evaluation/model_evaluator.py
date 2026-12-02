import torch
import torch.nn as nn


class ModelEvaluator:
    """
    Evaluates a global model using a fixed synthetic test dataset.
    """

    @staticmethod
    def create_test_data(num_samples=200, input_size=10):
        generator = torch.Generator().manual_seed(2026)

        labels = torch.arange(num_samples) % 2
        features = torch.randn(
            num_samples,
            input_size,
            generator=generator
        )

        features += labels.unsqueeze(1).float() * 1.5

        return features, labels.long()

    @staticmethod
    def evaluate(model, features, labels):
        model.eval()
        criterion = nn.CrossEntropyLoss()

        with torch.no_grad():
            predictions = model(features)
            loss = criterion(predictions, labels)
            predicted_classes = predictions.argmax(dim=1)
            accuracy = (predicted_classes == labels).float().mean()

        return {
            "test_samples": len(labels),
            "test_loss": loss.item(),
            "accuracy": accuracy.item()
        }


if __name__ == "__main__":
    from src.models.neural_network import EdgeNeuralNetwork

    model = EdgeNeuralNetwork()
    features, labels = ModelEvaluator.create_test_data()

    result = ModelEvaluator.evaluate(model, features, labels)

    print("MODEL EVALUATION TEST")
    print("Test samples:", result["test_samples"])
    print("Test loss:", round(result["test_loss"], 4))
    print("Accuracy:", f"{result['accuracy'] * 100:.2f}%")
