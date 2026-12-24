import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _prelu_sumsq_kernel(x_ptr, w_ptr, y_ptr, ssq_ptr,
                        B, C, HW, BLK: tl.constexpr):
    # One program per (b, c) row of a contiguous NCHW tensor.
    # PReLU along the flattened spatial (HW) axis; accumulate row sum of squares.
    # base = row start (int32), idx = base + offs (NO per-element int32 mul),
    # so this form avoids the per-element index arithmetic that aborted on CANN.
    r = tl.program_id(0)
    c = r % C
    wv = tl.load(w_ptr + c)
    base = (r // C * C + c) * HW
    offs = tl.arange(0, BLK)
    mask = offs < HW
    idx = base + offs
    xv = tl.load(x_ptr + idx, mask=mask, other=0.0)
    yv = tl.where(xv > 0, xv, xv * wv)
    tl.store(y_ptr + idx, yv, mask=mask)
    tl.store(ssq_ptr + r, tl.sum(yv * yv, 0))


@triton.jit
def _normalize_kernel(y_ptr, ssq_ptr, B, C, HW, BLK: tl.constexpr):
    # In-place L2-normalize each (b, c) row by its stored row norm.
    r = tl.program_id(0)
    c = r % C
    ss = tl.load(ssq_ptr + r)
    inv = tl.rsqrt(ss + 1e-12)
    base = (r // C * C + c) * HW
    offs = tl.arange(0, BLK)
    mask = offs < HW
    idx = base + offs
    yv = tl.load(y_ptr + idx, mask=mask, other=0.0)
    tl.store(y_ptr + idx, yv * inv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        x = x.contiguous()
        w = self.prelu.weight
        y = torch.empty_like(x)
        ssq = torch.empty((B * C,), device=x.device, dtype=x.dtype)
        BLK = triton.next_power_of_2(HW)
        _prelu_sumsq_kernel[(B * C,)](x, w, y, ssq, B, C, HW, BLK=BLK)
        _normalize_kernel[(B * C,)](y, ssq, B, C, HW, BLK=BLK)
        return y
