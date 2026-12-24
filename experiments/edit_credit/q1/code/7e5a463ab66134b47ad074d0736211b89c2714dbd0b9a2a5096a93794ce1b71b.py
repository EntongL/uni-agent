import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_gelu_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # sign(x) -> -1, 0, 1
    s = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    # tanh-approximation GELU: 0.5 * s * (1 + tanh(0.7978845608 * (s + 0.044715 * s^3)))
    inner = 0.7978845608028654 * (s + 0.044715 * s * s * s)
    c = 0.5 * s * (1.0 + tl.math.tanh(inner))
    tl.store(Y + offs, c, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _sign_gelu_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
