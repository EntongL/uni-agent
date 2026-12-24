import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_kernel(X, Y, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    # torch.round uses banker's rounding (round half to even)
    f = tl.floor(x)
    frac = x - f
    r = tl.where((frac > 0.5) | ((frac < 0.5) & (x >= 0)), f + 1, f)
    half = frac == 0.5
    r = tl.where(half, tl.where(f % 2 == 0, f, f + 1), r)
    tl.store(Y + offs, r)


class ModelNew(nn.Module):
    def __init__(self, input_shape=None):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        x = x.contiguous()
        x2 = x.reshape(-1)
        n = x2.numel()
        y = torch.empty_like(x2)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _round_kernel[grid](x2, y, BLOCK_SIZE=BLOCK_SIZE)
        return y.reshape(orig_shape)
