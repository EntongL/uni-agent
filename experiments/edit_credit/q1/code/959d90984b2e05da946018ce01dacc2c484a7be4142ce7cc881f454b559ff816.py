import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_softmax_exp(X, Y, W, BLOCK_SIZE: tl.constexpr):
    # One program per row of length W.
    r = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    m = cols < W
    base = X + r * W
    x = tl.load(base + cols, mask=m, other=float("-inf"))
    mx = tl.max(x, 0)
    ex = tl.exp(x - mx)
    denom = tl.sum(ex, 0)
    sm = ex / denom
    out = tl.exp(sm)
    tl.store(Y + r * W + cols, out, mask=m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        s = x.shape
        W = s[-1]
        R = 1
        for d in s[:-1]:
            R = R * d
        xr = x.view(R, W)
        yr = torch.empty_like(xr)
        grid = (R,)
        _row_softmax_exp[grid](xr, yr, W, BLOCK_SIZE=triton.next_power_of_2(W))
        return yr.view(s)
