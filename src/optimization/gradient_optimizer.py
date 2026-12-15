import math
import torch

from src.optimization.quantization import quantize_gradient
from src.optimization.sparsification import sparsify_gradient


def validate_compression(bits=None, keep_ratio=1.0):
    if bits is not None:
        if type(bits) is not int or not 2 <= bits <= 8:
            raise ValueError("Invalid quantization bits.")

    if (
        isinstance(keep_ratio, bool)
        or not isinstance(keep_ratio, (int, float))
        or not math.isfinite(keep_ratio)
        or not 0 < keep_ratio <= 1
    ):
        raise ValueError("Invalid gradient keep ratio.")


@torch.no_grad()
def optimize_gradients(parameters, bits=None, keep_ratio=1.0):
    validate_compression(bits, keep_ratio)

    for parameter in parameters:
        if parameter.grad is None:
            continue

        gradient = parameter.grad

        if bits is not None:
            gradient = quantize_gradient(gradient, bits)

        if keep_ratio < 1.0:
            gradient = sparsify_gradient(
                gradient, keep_ratio
            )

        parameter.grad.copy_(gradient)
