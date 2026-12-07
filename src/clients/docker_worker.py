import json
import os
from pathlib import Path

import torch

from src.clients.data_generator import generate_non_iid_data
from src.clients.edge_client import EdgeClient


def main():
    client_id = int(os.environ.get("CLIENT_ID", "0"))
    epochs = int(os.environ.get("LOCAL_EPOCHS", "2"))

    if client_id < 0 or epochs < 1:
        raise ValueError("Invalid client ID or training epochs.")

    # Identical initialization across containers for this experiment.
    torch.manual_seed(2026)

    client = EdgeClient(client_id=f"edge-{client_id:03d}")

    features, labels = generate_non_iid_data(
        num_samples=100,
        input_size=10,
        client_id=client_id
    )

    result = client.train(features, labels, epochs=epochs)

    output_dir = Path("/app/output")
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / f"client-{client_id}.pt"
    metrics_path = output_dir / f"client-{client_id}.json"

    torch.save(client.model.state_dict(), model_path)

    report = {
        "client_id": result["client_id"],
        "samples": result["samples"],
        "average_loss": result["average_loss"],
        "epochs": epochs,
        "class_0": int((labels == 0).sum().item()),
        "class_1": int((labels == 1).sum().item()),
        "model_file": model_path.name
    }

    metrics_path.write_text(json.dumps(report, indent=2))

    print("EDGE CLIENT TRAINING COMPLETED")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
