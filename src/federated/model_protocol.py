import torch


PROTOCOL_VERSION = 1


def encode_state_dict(state_dict):
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError("Model state must be a non-empty dictionary.")

    tensors = {}

    for name, tensor in state_dict.items():
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor):
            raise ValueError("Invalid model parameter.")

        if not torch.is_floating_point(tensor):
            raise ValueError(f"Parameter {name} must be floating point.")

        tensor = tensor.detach().cpu()

        if not torch.isfinite(tensor).all().item():
            raise ValueError(f"Parameter {name} contains non-finite values.")

        tensors[name] = {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "values": tensor.tolist()
        }

    return {
        "protocol_version": PROTOCOL_VERSION,
        "tensors": tensors
    }


def decode_state_dict(payload, reference_state):
    if not isinstance(payload, dict):
        raise ValueError("Invalid model payload.")

    if payload.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("Unsupported protocol version.")

    tensors = payload.get("tensors")

    if not isinstance(tensors, dict):
        raise ValueError("Missing tensor data.")

    if set(tensors) != set(reference_state):
        raise ValueError("Model parameter names do not match.")

    decoded = {}

    for name, reference in reference_state.items():
        item = tensors[name]

        if not isinstance(item, dict):
            raise ValueError(f"Invalid tensor record: {name}")

        if item.get("shape") != list(reference.shape):
            raise ValueError(f"Tensor shape mismatch: {name}")

        if item.get("dtype") != str(reference.dtype):
            raise ValueError(f"Tensor dtype mismatch: {name}")

        tensor = torch.tensor(
            item.get("values"),
            dtype=reference.dtype
        )

        if list(tensor.shape) != list(reference.shape):
            raise ValueError(f"Decoded tensor shape mismatch: {name}")

        if not torch.isfinite(tensor).all().item():
            raise ValueError(f"Non-finite tensor values: {name}")

        decoded[name] = tensor.to(reference.device)

    return decoded
