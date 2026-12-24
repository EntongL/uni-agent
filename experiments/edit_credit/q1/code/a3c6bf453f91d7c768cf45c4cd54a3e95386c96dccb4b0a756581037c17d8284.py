import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rem_tanh_kernel(X, Y, denom, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    xd = x.to(tl.float64)
    d = denom.to(tl.float64)
    r = xd - tl.floor(xd / d) * d
    r = r.to(tl.float32)
    y = tl.math.tanh(r)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, denominator):
        super().__init__()
        self.denominator = denominator

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _rem_tanh_kernel[grid](x, y, self.denominator, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
