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
    # round to nearest even (matches torch.round)
    floor_y = tl.math.floor(y)
    frac = y - floor_y
    rounded = tl.where(frac > 0.5, floor_y + 1.0,
                       tl.where(frac < 0.5, floor_y,
                                tl.where((floor_y % 2.0) == 0.0, floor_y, floor_y + 1.0)))
    tl.store(Out + offs, rounded, mask=mask)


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
