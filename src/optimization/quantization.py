import torch


def quantize_gradient(gradient, bits=8):
    """Symmetric quantization with floating-point reconstruction."""

    if type(bits) is not int or not 2 <= bits <= 8:
        raise ValueError("Quantization bits must be between 2 and 8.")

    if not torch.is_floating_point(gradient):
        raise ValueError("Gradient must be floating point.")

    if not torch.isfinite(gradient).all().item():
        raise ValueError("Gradient contains non-finite values.")

    if gradient.numel() == 0:
        return gradient.clone()

    peak = gradient.abs().max()

    if peak.item() == 0:
        return gradient.clone()

    qmax = (2 ** (bits - 1)) - 1

    quantized = torch.round(
        (gradient / peak) * qmax
    ).clamp(-qmax, qmax)

    reconstructed = (quantized / qmax) * peak

    return reconstructed.to(gradient.dtype)
