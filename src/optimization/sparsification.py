import math
import torch


def sparsify_gradient(gradient, keep_ratio=0.5):
    """Retain the largest gradients by absolute magnitude."""

    if (
        isinstance(keep_ratio, bool)
        or not isinstance(keep_ratio, (int, float))
        or not math.isfinite(keep_ratio)
        or not 0 < keep_ratio <= 1
    ):
        raise ValueError("Keep ratio must be in (0, 1].")

    if not torch.is_floating_point(gradient):
        raise ValueError("Gradient must be floating point.")

    if not torch.isfinite(gradient).all().item():
        raise ValueError("Gradient contains non-finite values.")

    flattened = gradient.reshape(-1)

    if flattened.numel() == 0 or keep_ratio == 1:
        return gradient.clone()

    k = max(1, math.ceil(
        flattened.numel() * keep_ratio
    ))

    indices = torch.topk(
        flattened.abs(), k
    ).indices

    sparse = torch.zeros_like(flattened)

    sparse[indices] = flattened[indices]

    return sparse.reshape(gradient.shape)
