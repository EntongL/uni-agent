import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _prelu_sumsq_kernel(x_ptr, w_ptr, y_ptr, ssq_ptr,
                        B, C, HW,
                        BLK: tl.constexpr):
    # one program per row b; accumulate PReLU output and sumsq
    b = tl.program_id(0)
    base = x_ptr + b * C * HW
    ybase = y_ptr + b * C * HW
    acc = tl.zeros((BLK,), dtype=x_ptr.dtype.element_ty)
    for c in range(C):
        offs = tl.arange(0, BLK)
        mask = offs < HW
        xv = tl.load(base + c * HW + offs, mask=mask, other=0.0)
        wv = tl.load(w_ptr + c)
        yv = tl.where(xv > 0, xv, xv * wv)
        tl.store(ybase + c * HW + offs, yv, mask=mask)
        acc += yv * yv
    tl.store(ssq_ptr + b, tl.sum(acc, 0))


@triton.jit
def _normalize_kernel(y_ptr, ssq_ptr, B, C, HW,
                      BLK: tl.constexpr):
    # one program per row b; normalize y by row norm
    b = tl.program_id(0)
    ss = tl.load(ssq_ptr + b)
    inv = tl.rsqrt(ss + 1e-12)
    ybase = y_ptr + b * C * HW
    for c in range(C):
        offs = tl.arange(0, BLK)
        mask = offs < HW
        yv = tl.load(ybase + c * HW + offs, mask=mask, other=0.0)
        tl.store(ybase + c * HW + offs, yv * inv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)
        self._num_parameters = num_parameters

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        x2d = x.reshape(B, C, HW).contiguous()
        w = self.prelu.weight
        y = torch.empty_like(x2d)
        ssq = torch.empty((B,), device=x.device, dtype=x.dtype)
        BLK = triton.next_power_of_2(HW)
        _prelu_sumsq_kernel[(B,)](x2d, w, y, ssq, B, C, HW, BLK=BLK)
        _normalize_kernel[(B,)](y, ssq, B, C, HW, BLK=BLK)
        return y.reshape(B, C, H, W)
