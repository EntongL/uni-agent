import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_hardswish_kernel(X_ptr, OUT_ptr, n_elements,
                           BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X_ptr + offsets, mask=mask)

    # GELU tanh approximation: 0.5*x*(1+tanh(sqrt(2/pi)*(x + 0.044715*x^3)))
    # This is commonly used and might match NPU implementation better
    kAlpha = 0.7978845608028654  # sqrt(2/pi)
    kCoeff = 0.044715

    x3 = x * x * x
    inner = kAlpha * (x + kCoeff * x3)
    # tanh approximation using exp
    # tanh(z) = (exp(2z) - 1) / (exp(2z) + 1)
    two_z = 2.0 * inner
    exp_2z = tl.exp(two_z)
    tanh_val = (exp_2z - 1.0) / (exp_2z + 1.0)

    gelu_out = 0.5 * x * (1.0 + tanh_val)

    # Hardswish: x * relu6(x + 3) / 6
    relu6 = tl.maximum(tl.minimum(gelu_out + 3.0, 6.0), 0.0)
    hardswish_out = gelu_out * relu6 / 6.0

    tl.store(OUT_ptr + offsets, hardswish_out, mask=mask)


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

        _gelu_hardswish_kernel[grid](x_flat, out, n_elements,
                                     BLOCK_SIZE=BLOCK_SIZE)

        return out.reshape(x_shape)
