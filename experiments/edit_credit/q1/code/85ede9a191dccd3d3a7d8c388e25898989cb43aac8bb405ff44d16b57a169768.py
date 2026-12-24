import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Y,
                         C, HW,
                         BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    row = tl.program_id(0)

    c_off = tl.arange(0, BLOCK_C)
    hw_off = tl.arange(0, BLOCK_HW)
    c_mask = c_off < C

    m = tl.full((BLOCK_C,), float('-inf'), tl.float32)
    denom = tl.zeros((BLOCK_C,), tl.float32)

    for start in range(0, HW, BLOCK_HW):
        h = start + hw_off
        mask = (c_mask[:, None]) & (h[None, :] < HW)
        addr = row * C * HW + c_off[:, None] * HW + h[None, :]
        x = tl.load(X + addr, mask=mask, other=float('-inf'))
        t = tl.math.tanh(x)
        m = tl.maximum(m, tl.max(t, axis=1))

    for start in range(0, HW, BLOCK_HW):
        h = start + hw_off
        mask = (c_mask[:, None]) & (h[None, :] < HW)
        addr = row * C * HW + c_off[:, None] * HW + h[None, :]
        x = tl.load(X + addr, mask=mask, other=float('-inf'))
        t = tl.math.tanh(x)
        denom += tl.sum(tl.exp(t - m[:, None]), axis=1)

    for start in range(0, HW, BLOCK_HW):
        h = start + hw_off
        mask = (c_mask[:, None]) & (h[None, :] < HW)
        addr = row * C * HW + c_off[:, None] * HW + h[None, :]
        x = tl.load(X + addr, mask=mask, other=float('-inf'))
        t = tl.math.tanh(x)
        out = tl.exp(t - m[:, None]) / denom[:, None]
        tl.store(Y + addr, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        y = torch.empty_like(x)

        HW = H * W
        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_HW = 4096

        _tanh_softmax_kernel[(N,)](x, y, C, HW,
                                   BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW)
        return y
