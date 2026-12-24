import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(x_ptr, w_ptr, y_ptr,
                  B, C, HW,
                  BLK: tl.constexpr):
    # one program per row b in [0, B)
    b = tl.program_id(0)
    base = x_ptr + b * C * HW
    # pass 1: PReLU + sumsq
    ssq = tl.zeros((BLK,), dtype=x_ptr.dtype.element_ty)
    for c in tl.static_range(C):
        offs = tl.arange(0, BLK)
        mask = offs < HW
        xv = tl.load(base + c * HW + offs, mask=mask, other=0.0)
        wv = tl.load(w_ptr + c)
        yv = tl.where(xv > 0, xv, xv * wv)
        tl.store(y_ptr + b * C * HW + c * HW + offs, yv, mask=mask)
        ssq += yv * yv
    ss = tl.sum(ssq, 0)
    inv = tl.rsqrt(ss + 1e-12)
    # pass 2: normalize in place
    ybase = y_ptr + b * C * HW
    for c in tl.static_range(C):
        offs = tl.arange(0, BLK)
        mask = offs < HW
        yv = tl.load(ybase + c * HW + offs, mask=mask, other=0.0)
        tl.store(ybase + c * HW + offs, yv * inv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)
        # keep weight as a plain tensor for triton access
        self._num_parameters = num_parameters

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        x2d = x.reshape(B, C, HW)
        w = self.prelu.weight
        # ensure contiguous
        x2d = x2d.contiguous()
        y = torch.empty_like(x2d)
        BLK = triton.next_power_of_2(HW)
        _prelu_kernel[(B,)](x2d, w, y, B, C, HW, BLK=BLK)
        return y.reshape(B, C, H, W)
