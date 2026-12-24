import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_round_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.math.tanh(x)
    # round half to even (matches torch.round)
    r = tl.math.floor(y)
    frac = y - r
    r_up = r + 1.0
    # when frac == 0.5, round to even
    cond = (frac > 0.5) | ((frac == 0.5) & ((r.to(tl.int32) % 2) == 1))
    y = tl.where(cond, r_up, r)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = ((n + block - 1) // block,)
        _tanh_round_kernel[grid](x, out, n, BLOCK=block)
        return out
