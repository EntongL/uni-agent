import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxmul_kernel(X, OUT, HW, C, sf, BC: tl.constexpr):
    # Row-major [B, C, HW]; HW contiguous. One program per (b, hw) row.
    # CANN Triton rejects any expression that mixes two different-length rank-1
    # tensors, and requires tl.arange bounds to be tl.constexpr. So EVERY address
    # below is a SINGLE tl.arange vector + scalars (never a sum of two vectors,
    # never a 2D index tensor); scalar // and % follow the proven sibling idiom.
    #   b  = pid // (C*HW)          ; hw = pid % (C*HW)
    #   row = b*HW + hw             (scalar base of this (b,hw) row)
    #   x  = X[row + arange(BC)]            (BC==C, in-row channel slice, 1D vector)
    #   xv = X[row + arange(BC)*HW]         (the C channel values of this hw, 1D vector)
    #   xm = tl.max(xv, 0)                  (scalar)
    #   out= x * sf * xm                    (matches x*scaling_factor*torch.max(dim=1,keepdim))
    pid = tl.program_id(0)
    b = pid // (C * HW)
    hw = pid % (C * HW)
    row = b * HW + hw
    x = tl.load(X + row + tl.arange(0, BC))
    xv = tl.load(X + row + tl.arange(0, BC) * HW)
    xm = tl.max(xv, 0)
    tl.store(OUT + row + tl.arange(0, BC), x * sf * xm)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape[0], x.shape[self.dims], x.shape[self.dims + 1], x.shape[self.dims + 2]
        HW = H * W
        out = torch.empty_like(x)
        _maxmul_kernel[(B * HW,)](x, out, HW, C, float(self.scaling_factor), BC=C)
        return out
