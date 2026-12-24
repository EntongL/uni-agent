import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_abs_kernel(X, Out, B, H, W, NUM_ROWS, C: tl.constexpr, BLOCK: tl.constexpr):
    # Each row is one (b, h, w) spatial location; LogSoftmax is over the
    # channel (dim=1) axis, so the 3 values are x[b, c, h, w] for c in 0..C-1.
    num_prog = tl.num_programs(0)
    for row in range(tl.program_id(0), NUM_ROWS, num_prog):
        hw = row % (H * W)
        bh = row // (H * W)
        b = bh // H
        h = bh % H
        w = hw % W
        hh = hw // W
        base = (b * H + h) * W + w
        c = tl.arange(0, C)
        x = tl.load(X + (base + c * (H * W)).to(tl.int64))
        e = tl.exp(x)
        s = tl.sum(e)
        out = tl.abs(x - tl.log(s))
        tl.store(Out + (base + c * (H * W)).to(tl.int64), out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        NUM_ROWS = B * H * W
        grid = (256,)
        _logsoftmax_abs_kernel[grid](x, out, B, H, W, NUM_ROWS, C=C, BLOCK=1)
        return out
