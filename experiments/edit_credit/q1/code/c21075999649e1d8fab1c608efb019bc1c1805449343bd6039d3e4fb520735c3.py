import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_loop_kernel(X, Y, B, C, H, W, HW, BC,
                              BLOCK: tl.constexpr):
    # Softmax of tanh over the channel axis (dim=1) of an NCHW tensor.
    # One program per (b, c) line; the HW extent is reduced with a SINGLE
    # loop and SCALAR accumulators (tl.max / tl.sum over scalars).  There is
    # no tl.reduce over an axis and no per-element program, so no partial or
    # broadcast reduction can occur.  Contiguous NCHW mapping; float32 only.
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C

    base_x = b * (C * HW) + c * HW
    base_y = b * (C * HW) + c * HW

    offs = tl.arange(0, BLOCK)

    # ---- Pass 1: reduce tanh over the whole HW line (scalar accumulators)
    x_max = -float('inf')
    x_sum = 0.0
    for i in range(0, HW, BLOCK):
        o = i + offs
        m = o < HW
        v = tl.load(X + base_x + o, mask=m, other=-float('inf')).to(tl.float32)
        t = tl.math.tanh(v)
        x_max = tl.maximum(x_max, t)
        x_sum += tl.sum(tl.exp(t - x_max) * m.to(tl.float32))

    # ---- Pass 2: softmax = exp(t - max) / sum, contiguous store
    for i in range(0, HW, BLOCK):
        o = i + offs
        m = o < HW
        v = tl.load(X + base_x + o, mask=m, other=-float('inf')).to(tl.float32)
        t = tl.math.tanh(v)
        out = tl.exp(t - x_max) / x_sum
        tl.store(Y + base_y + o, out, mask=m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        y = torch.empty_like(x)
        BC = B * C
        BLOCK = 256
        _tanh_softmax_loop_kernel[(BC,)](x, y, B, C, H, W, HW, BC, BLOCK)
        return y
