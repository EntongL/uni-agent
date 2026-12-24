import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_gelu_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    v = x * x
    # erf(v/sqrt(2)) via tanh identity with expm1 for precision.
    # z = 0.7978845608028654*v + 0.044715*v^3
    z = (0.7978845608028654 * v) + (0.044715 * v * v * v)
    az = tl.abs(z)
    e = tl.expm1(2.0 * az)   # e = expm1(2*|z|) in [-1, ~1.9e308]
    r = 1.0 / (1.0 + e)
    tanh = r * (1.0 - r)     # tanh(|z|) in [0,1), no overflow
    erf = tl.where(z >= 0.0, tanh, -tanh)
    out = 0.5 * v * (1.0 + erf)
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _pow_gelu_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
