import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Y,
                         C, HW,
                         BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    row = tl.program_id(0)
    base = row * C * HW

    c_off = tl.arange(0, BLOCK_C)
    hw_off = tl.arange(0, BLOCK_HW)
    off = c_off[:, None] * HW + hw_off[None, :]

    mask = (c_off[:, None] < C) & (hw_off[None, :] < HW)

    x = tl.load(X + base + off, mask=mask, other=float('-inf'))
    t = tl.math.tanh(x)

    m = tl.max(t, axis=1)
    e = tl.exp(t - m[:, None])
    denom = tl.sum(e, axis=1)
    out = e / denom[:, None]
    tl.store(Y + base + off, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        y = torch.empty_like(x)

        HW = H * W
        BLOCK_HW = triton.next_power_of_2(HW)
        BLOCK_C = triton.next_power_of_2(C)

        _tanh_softmax_kernel[(N,)](x, y, C, HW,
                                   BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW)
        return y
