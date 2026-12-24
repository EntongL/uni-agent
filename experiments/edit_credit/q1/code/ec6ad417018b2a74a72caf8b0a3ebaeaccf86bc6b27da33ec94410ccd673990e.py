import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(xp, yp, B, HW, HWm, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < HWm
    r = i // B
    b = i - r * B
    x0 = tl.load(xp + b * HW + 0 * HWm + r, mask=m, other=0.0).to(tl.float32)
    x1 = tl.load(xp + b * HW + 1 * HWm + r, mask=m, other=0.0).to(tl.float32)
    x2 = tl.load(xp + b * HW + 2 * HWm + r, mask=m, other=0.0).to(tl.float32)
    t0 = 2.0 / (1.0 + tl.exp(-2.0 * x0)) - 1.0
    t1 = 2.0 / (1.0 + tl.exp(-2.0 * x1)) - 1.0
    t2 = 2.0 / (1.0 + tl.exp(-2.0 * x2)) - 1.0
    mrow = tl.maximum(tl.maximum(t0, t1), t2)
    e0 = tl.exp(t0 - mrow)
    e1 = tl.exp(t1 - mrow)
    e2 = tl.exp(t2 - mrow)
    s = e0 + e1 + e2
    tl.store(yp + i, e0 / s, mask=m)
    tl.store(yp + HWm + i, e1 / s, mask=m)
    tl.store(yp + 2 * HWm + i, e2 / s, mask=m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, D, H, W = x.shape
        HW = H * W
        HWm = B * HW
        xp = x.npu().float()
        yp = torch.empty_like(xp)
        BLOCK = 128
        grid = (triton.cdiv(HWm, BLOCK),)
        _tanh_softmax_kernel[grid](xp, yp, B, HW, HWm, BLOCK=BLOCK)
        return yp
