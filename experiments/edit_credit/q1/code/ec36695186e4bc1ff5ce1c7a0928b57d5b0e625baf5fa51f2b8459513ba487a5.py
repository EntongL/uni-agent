import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(Xp, Yp,
                         C, HW, NCHW,
                         BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    row = tl.program_id(0)
    ch = row % C
    n = row // C
    base = n * NCHW + ch * HW

    offs_c = tl.arange(0, BLOCK_C)
    offs_hw = tl.arange(0, BLOCK_HW)
    mask = (offs_c[:, None] < C) & (offs_hw[None, :] < HW)
    ptr = Xp + (base + offs_c[:, None] * HW + offs_hw[None, :])
    x = tl.load(ptr, mask=mask, other=float("-inf"))

    # tanh(a) = 2*sigmoid(2a) - 1, with sigmoid(t) = 1/(1+exp(-t))
    t = tl.math.exp(-2.0 * x)
    sig = 1.0 / (1.0 + t)
    y = 2.0 * sig - 1.0

    m = tl.max(y, 1)
    e = tl.math.exp(y - m)
    s = tl.sum(e, 1)
    out = e / s
    out = tl.where(mask, out, 0.0)
    tl.store(Yp + (base + offs_c[:, None] * HW + offs_hw[None, :]), out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        NCHW = C * HW
        out = torch.empty_like(x)
        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_HW = triton.next_power_of_2(HW)
        _tanh_softmax_kernel[(N * C,)](x, out, C, HW, NCHW,
                                       BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW)
        return out
