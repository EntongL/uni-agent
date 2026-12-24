import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_gelu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # reference computes torch.pow(x, 2) then GELU (erf definition, float32).
    # torch.pow(x, 2) for integer power 2 == x * x exactly in float32, and this
    # Triton build does not expose tl.pow, so square via multiplication.
    x2 = x * x
    # Match torch.nn.GELU(erf) CUDA op order exactly: x * 0.5 * (erf(x * M_SQRT1_2) + 1).
    y = x2 * 0.5 * (tl.erf(x2 * 0.70710678118654752440) + 1.0)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _pow_gelu_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
