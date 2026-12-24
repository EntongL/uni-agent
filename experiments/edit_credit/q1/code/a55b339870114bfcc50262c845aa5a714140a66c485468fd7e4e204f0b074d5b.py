import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_gelu_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    s = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    # F.gelu tanh approximation: 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715 x^3)))
    k0 = 0.7978845608028654
    k1 = 0.044715
    v = s * (k0 * s + k1 * s * s * s)
    out = 0.5 * s * (1.0 + tl.math.tanh(v))
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _sign_gelu_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
