import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _prelu_sumsq_kernel(x_ptr, w_ptr, ssq_ptr,
                        B, C, H, W, HW, BLK: tl.constexpr):
    # One program per (b, c).  Reads NCHW x, applies PReLU per channel,
    # and stores the sum of squares of the PReLU output into ssq[b, c].
    #   x[b, c, h, w] = x_ptr[(b*C + c)*HW + h*W + w]
    b = tl.program_id(0)
    c = tl.program_id(1)
    wv = tl.load(w_ptr + c)
    hw = tl.arange(0, BLK)
    h = hw // W
    w = hw % W
    mask = hw < HW
    xidx = (b * C + c) * HW + h * W + w
    xv = tl.load(x_ptr + xidx, mask=mask, other=0.0)
    yv = tl.where(xv > 0, xv, xv * wv)
    tl.store(ssq_ptr + b * C + c, tl.sum(yv * yv, 0))


@triton.jit
def _prelu_normalize_kernel(x_ptr, w_ptr, ssq_ptr, y_ptr,
                            B, C, H, W, HW, BLK: tl.constexpr):
    # One program per (b, c).  Recomputes PReLU, scales by the per-channel
    # L2 norm (rsqrt of ssq[b, c]), and writes the NCHW output directly.
    b = tl.program_id(0)
    c = tl.program_id(1)
    wv = tl.load(w_ptr + c)
    ss = tl.load(ssq_ptr + b * C + c)
    inv = tl.rsqrt(ss + 1e-12)
    hw = tl.arange(0, BLK)
    h = hw // W
    w = hw % W
    mask = hw < HW
    xidx = (b * C + c) * HW + h * W + w
    xv = tl.load(x_ptr + xidx, mask=mask, other=0.0)
    yv = tl.where(xv > 0, xv, xv * wv)
    tl.store(y_ptr + xidx, yv * inv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        x = x.contiguous()
        w = self.prelu.weight
        ssq = torch.empty((B * C,), device=x.device, dtype=x.dtype)
        y = torch.empty_like(x)
        BLK = triton.next_power_of_2(HW)
        _prelu_sumsq_kernel[(B, C)](x, w, ssq, B, C, H, W, HW, BLK=BLK)
        _prelu_normalize_kernel[(B, C)](x, w, ssq, y, B, C, H, W, HW, BLK=BLK)
        return y
