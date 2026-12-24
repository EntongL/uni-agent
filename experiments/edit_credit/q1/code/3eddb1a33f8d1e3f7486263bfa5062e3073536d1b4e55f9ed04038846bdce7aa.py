import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_abs_kernel(X, Out, B, H, W, BLOCK_M: tl.constexpr, C: tl.constexpr):
    # Each program handles one (b, h, w) spatial location: 3 channels.
    # LogSoftmax is over the channel (dim=1) axis, so for a fixed (b,h,w)
    # the three values are x[b, c, h, w] for c in 0..C-1.
    pid = tl.program_id(0)
    # spatial index over H*W
    hw = pid % (H * W)
    bh = pid // (H * W)
    b = bh // H
    h = bh % H
    w = hw % W
    hh = hw // W
    base = (b * H + h) * W + w
    c = tl.arange(0, C)
    # stride between channels = H*W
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
        M = B * H * W
        grid = (M,)
        _logsoftmax_abs_kernel[grid](x, out, B, H, W, BLOCK_M=1, C=C)
        return out
