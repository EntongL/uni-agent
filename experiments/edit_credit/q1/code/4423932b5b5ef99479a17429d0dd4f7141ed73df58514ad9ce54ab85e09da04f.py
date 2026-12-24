import torch
import torch.nn as nn
import triton
import triton.language as tl

# Operator: out = GELU(x^2).  torch.nn.GELU (default 'none') defines
#   GELU(z) = 0.5 * z * (1 + erf(z / sqrt(2)))
# and computes it elementwise in fp32.  We mirror that exact fp32 chain in
# Triton: fp32 pow, fp32 erf, same rounding order as PyTorch's gelu_kernel.
_INV_SQRT2 = 0.7071067811865476


@triton.jit
def _pow2_gelu_kernel(X, Y, N, INV_SQRT2, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = x * x
    y = 0.5 * y * (1.0 + tl.erf(y * INV_SQRT2))
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _pow2_gelu_kernel[grid](x, y, N, _INV_SQRT2, BLOCK_SIZE=BLOCK_SIZE)
        return y
