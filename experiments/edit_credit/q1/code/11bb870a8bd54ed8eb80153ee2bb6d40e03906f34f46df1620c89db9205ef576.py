import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_pow_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x2 = x * x
    # tanh-based GELU approximation, very accurate for x2 >= 0
    # 0.5*x2*(1+tanh(sqrt(2/pi)*(x2+0.044715*x2^3)))
    t = 0.7978845608028654 * (x2 + 0.044715 * x2 * x2 * x2)
    out = 0.5 * x2 * (1.0 + tl.math.tanh(t))
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _gelu_pow_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
