import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rem_tanh_kernel(X, OUT, d_f, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # torch.remainder(x, d) with positive scalar divisor d:
    # fmod-based, result sign follows divisor (positive).
    # r = x - floor(x/d)*d
    xd = x / d_f
    fl = tl.floor(xd)
    r = x - fl * d_f
    # tanh(r) = (e^{2r} - 1) / (e^{2r} + 1)
    e2r = tl.exp(2.0 * r)
    y = (e2r - 1.0) / (e2r + 1.0)
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, denominator):
        super().__init__()
        self.denominator = denominator

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty_like(x)
        d_f = float(self.denominator)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _rem_tanh_kernel[grid](x, out, d_f, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
