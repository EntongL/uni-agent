import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Y, HW,
                         C: tl.constexpr, BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    hw = pid * BLOCK_HW + tl.arange(0, BLOCK_HW)
    c = tl.arange(0, C)
    mask = hw < HW

    # per-channel contiguous bases: element (c, hw) lives at c*HW + hw
    xb = X + (c * HW)[:, None]
    yb = Y + (c * HW)[:, None]
    hw2 = hw[None, :]
    cmask = mask[None, :]

    xt = tl.math.tanh(tl.load(xb + hw2, mask=cmask, other=0.0))
    m = tl.max(xt, 0)
    e = tl.exp(xt - m[None, :])
    s = tl.sum(e, 0)
    out = e / s[None, :]

    tl.store(yb + hw2, out, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        HW = H * W
        y = torch.empty_like(x)
        BLOCK_HW = 128
        grid = (triton.cdiv(HW, BLOCK_HW),)
        _tanh_softmax_kernel[grid](x, y, HW, C, BLOCK_HW)
        return y
