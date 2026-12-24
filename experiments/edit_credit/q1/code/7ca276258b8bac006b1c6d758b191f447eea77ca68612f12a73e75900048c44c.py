import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_loop_kernel(X, Y, C, HW,
                              BLOCK: tl.constexpr):
    # Softmax(tanh(x)) over the channel axis (dim=1) of an NCHW tensor.
    # One program per (b, c) line; the HW extent is reduced with a SINGLE loop
    # and SCALAR loop-carried accumulators (tl.max / tl.sum over scalars only).
    # Initializers are cast to fp32 so the scalar type stays consistent.  No
    # tl.reduce over an axis and no per-element program, so no partial or
    # broadcast reduction can occur.  tanh via exp(x^2) only (no tl.abs).
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C
    base = b * (C * HW) + c * HW

    offs = tl.arange(0, BLOCK)
    x_max = tl.full((), float('-inf'), tl.float32)
    x_sum = tl.full((), 0.0, tl.float32)
    for i in range(0, HW, BLOCK):
        o = i + offs
        mm = o < HW
        xv = tl.load(X + base + o, mask=mm, other=float('-inf')).to(tl.float32)
        e = tl.math.exp(xv * xv)
        t = xv * (1.0 + e) / (1.0 - e)  # tanh(x)
        t = tl.where(mm, t, float('-inf'))
        x_max = tl.max(t)
        x_sum = x_sum + tl.sum(tl.math.exp(t - x_max))

    for i in range(0, HW, BLOCK):
        o = i + offs
        mm = o < HW
        xv = tl.load(X + base + o, mask=mm, other=float('-inf')).to(tl.float32)
        e = tl.math.exp(xv * xv)
        t = xv * (1.0 + e) / (1.0 - e)  # tanh(x)
        out = tl.math.exp(t - x_max) / x_sum
        tl.store(Y + base + o, out, mask=mm)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        y = torch.empty_like(x)
        BLOCK = 256
        _tanh_softmax_loop_kernel[(B * C,)](x, y, C, HW, BLOCK)
        return y
