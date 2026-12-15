import base64
import json
import os
import sys

import torch

from src.clients.data_generator import generate_non_iid_data
from src.clients.edge_client import EdgeClient
from src.federated.model_protocol import (
    encode_state_dict,
    decode_state_dict
)


def main():
    client_id = int(os.environ.get("CLIENT_ID", "0"))
    epochs = int(os.environ.get("LOCAL_EPOCHS", "2"))

    if client_id < 0 or epochs < 1:
        raise ValueError("Invalid client ID or training epochs.")

    request = json.load(sys.stdin)

    if not isinstance(request, dict):
        raise ValueError("Invalid worker request.")

    if request.get("protocol_version") != 1:
        raise ValueError("Unsupported worker protocol version.")

    if isinstance(request.get("epochs"), bool):
        raise ValueError("Invalid training epochs.")

    requested_epochs = request.get("epochs", epochs)

    if not isinstance(requested_epochs, int) or requested_epochs < 1:
        raise ValueError("Training epochs must be a positive integer.")

    torch.set_num_threads(1)

    client = EdgeClient(
        client_id=f"edge-{client_id:03d}",
        quantization_bits=request.get("quantization_bits"),
        keep_ratio=request.get("keep_ratio", 1.0)
    )

    global_state = decode_state_dict(
        request.get("global_state"),
        client.model.state_dict()
    )

    client.model.load_state_dict(global_state)

    features, labels = generate_non_iid_data(
        num_samples=100,
        input_size=10,
        client_id=client_id
    )

    result = client.train(
        features,
        labels,
        epochs=requested_epochs
    )

    mode = request.get("aggregation_mode", "plaintext")

    if mode not in ("plaintext", "encrypted"):
        raise ValueError("Unsupported aggregation mode.")

    if mode == "encrypted":
        from src.security.fhe_encryption import FHEPublicKeyClient

        public_context = base64.b64decode(
            request["public_context"],
            validate=True
        )

        encryptor = FHEPublicKeyClient(public_context)

        flattened = torch.cat([
            tensor.detach().cpu().reshape(-1).float()
            for tensor in client.model.state_dict().values()
        ])

        weighted = flattened * result["samples"]

        if not torch.isfinite(weighted).all().item():
            raise ValueError("Non-finite weighted model parameters.")

        ciphertext = encryptor.encrypt_weights(
            weighted.tolist()
        )

        response = {
            "protocol_version": 1,
            "client_id": result["client_id"],
            "samples": result["samples"],
            "epochs": requested_epochs,
            "encrypted_update": base64.b64encode(
                ciphertext
            ).decode("ascii")
        }

        sys.stdout.write(json.dumps(response))
        sys.stdout.flush()
        return

    response = {
        "protocol_version": 1,
        "client_id": result["client_id"],
        "samples": result["samples"],
        "average_loss": result["average_loss"],
        "epochs": requested_epochs,
        "class_0": int((labels == 0).sum().item()),
        "class_1": int((labels == 1).sum().item()),
        "global_state": encode_state_dict(client.model.state_dict())
    }

    # Standard output contains only the machine-readable response.
    sys.stdout.write(json.dumps(response))
    sys.stdout.flush()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"EDGE WORKER ERROR: {exc}", file=sys.stderr)
        raise
