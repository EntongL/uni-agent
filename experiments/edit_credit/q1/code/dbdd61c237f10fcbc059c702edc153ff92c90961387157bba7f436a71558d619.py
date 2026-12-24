import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_tanh(x):
    # Tanh approximation of GELU:
    # GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    # This is what PyTorch nn.GELU(approximate='tanh') uses
    # and likely what NPU backend uses by default
    sqrt_2_over_pi = 0.7978845608028654  # sqrt(2/pi)
    x_cube = x * x * x
    inner = x + 0.044715 * x_cube
    tanh_val = tl.math.tanh(sqrt_2_over_pi * inner)
    return 0.5 * x * (1.0 + tanh_val)


@triton.jit
def _gelu_hardswish_kernel(X_ptr, OUT_ptr, n_elements,
                           BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X_ptr + offsets, mask=mask)

    # GELU (tanh approximation)
    gelu_x = _gelu_tanh(x)

    # Hardswish: x * relu6(x + 3) / 6
    relu6_val = tl.minimum(tl.maximum(gelu_x + 3.0, 0.0), 6.0)
    out = gelu_x * relu6_val / 6.0

    tl.store(OUT_ptr + offsets, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_shape = x.shape
        x_flat = x.reshape(-1)
        n_elements = x_flat.numel()

        out = torch.empty_like(x_flat)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

        _gelu_hardswish_kernel[grid](x_flat, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        return out.reshape(x_shape)
