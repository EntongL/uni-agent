import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxmul_kernel(X, OUT, HW, C, sf, BC: tl.constexpr):
    # Each program handles one (b, c) plane: X[b, c, :]. HW contiguous.
    # CANN Triton forbids any expression mixing two different-length rank-1
    # tensors (even a scalar from one op + a vector from another). Every
    # expression here uses at most ONE rank-1 tensor (the HW-plane arange) or
    # only scalars, so nothing triggers make_shape_compatible:
    #   offs = pid*C*HW + arange(HW)            -> scalar + length-HW vector
    #   xv   = X + offs + arange(BC)*HW         -> length-HW + length-BC vector
    #   xm   = tl.max(xv, 0)                    -> scalar
    #   res  = tl.load(X+offs) * sf * xm        -> length-HW vector
    pid = tl.program_id(0)
    offs = pid * C * HW + tl.arange(0, HW)
    xv = tl.load(X + offs + tl.arange(0, BC) * HW)
    xm = tl.max(xv, 0)
    x = tl.load(X + offs)
    tl.store(OUT + offs, x * sf * xm)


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
        _maxmul_kernel[(B * C * HW,)](x, out, HW, C, float(self.scaling_factor), BC=C)
        return out
