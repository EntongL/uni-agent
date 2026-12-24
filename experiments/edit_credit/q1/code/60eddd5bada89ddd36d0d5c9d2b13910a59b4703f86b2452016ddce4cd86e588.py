import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(Xp, Yp, C, HW, H, W):
    # One program per (n, h, w) spatial position.  Softmax runs over the C
    # (channel) axis of the input x[n, c, h, w] after y = tanh(x).
    #
    # No tl.arange / 2D tile is used at all, so nothing can be mis-sized:
    # each element is loaded as a scalar.  Streaming over C happens in two
    # passes with plain (unmasked) loops over the runtime value of C.
    # tanh(v) is computed as 2*sigmoid(2*v) - 1.
    p = tl.program_id(0)
    w = p % W
    t = p // W
    h = t % H
    n = t // H
    hw = (h * W + w)

    mrow = float("-inf")
    ssum = 0.0
    for c in range(C):
        val = tl.load(Xp + (n * C + c) * HW + hw)
        y = tl.sigmoid(2.0 * val) * 2.0 - 1.0
        mn = tl.maximum(mrow, y)
        ssum = ssum * tl.exp(mrow - mn) + tl.exp(y - mn)
        mrow = mn
    inv = 1.0 / ssum

    for c in range(C):
        val = tl.load(Xp + (n * C + c) * HW + hw)
        y = tl.sigmoid(2.0 * val) * 2.0 - 1.0
        tl.store(Yp + (n * C + c) * HW + hw, tl.exp(y - mrow) * inv)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        grid = (N * H * W,)
        _tanh_softmax_kernel[grid](x, out, C, HW, H, W)
        return out
