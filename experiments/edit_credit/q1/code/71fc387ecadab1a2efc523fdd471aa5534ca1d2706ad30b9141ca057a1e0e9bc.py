import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Y,
                         C, H, W,
                         BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    row = tl.program_id(0)
    base = row * C

    c_off = tl.arange(0, BLOCK_C)
    hw_off = tl.arange(0, BLOCK_HW)

    x = tl.load(X + base + c_off * (H * W) + hw_off)
    t = tl.math.tanh(x)

    m = tl.max(t, axis=1)
    e = tl.exp(t - m)
    denom = tl.sum(e, axis=1)
    out = e / denom
    tl.store(Y + base + c_off * (H * W) + hw_off, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        y = torch.empty_like(x)

        BLOCK_C = 16
        BLOCK_HW = triton.next_power_of_2(H * W)

        _tanh_softmax_kernel[(N,)](x, y, C, H, W,
                                   BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW)
        return y
