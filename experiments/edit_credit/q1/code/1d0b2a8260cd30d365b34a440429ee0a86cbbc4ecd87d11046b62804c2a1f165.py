import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused GroupNorm: each program BLOCKS over a contiguous run of (n, c) rows
# (grid = ceil(N*C / BLOCK) <= 65535, the NPU coreDim limit).  num_groups ==
# num_channels == C, so each (n, c) row of HW spatial elements is a whole
# GroupNorm group.  HW is constexpr (arange reaches the compiler).  Per row:
# mean/var reduce over the row; affine weight[c], bias[c] applied; store row.
@triton.jit
def _gn_fused(x_ptr, weight_ptr, bias_ptr, y_ptr, C, BLOCK: tl.constexpr,
              HW: tl.constexpr, eps: tl.constexpr):
    off = tl.arange(0, HW)
    r0 = tl.program_id(0) * BLOCK
    r1 = r0 + BLOCK
    for r in range(r0, r1):
        base = r * HW
        xf = tl.load(x_ptr + base + off).to(tl.float32)
        s = tl.sum(xf)
        s2 = tl.sum(xf * xf)
        mean = s / HW
        var = (s2 - HW * mean * mean) / (HW - 1)
        invstd = tl.rsqrt(var + eps)
        n = r // C
        c = r - n * C
        w = tl.load(weight_ptr + c).to(tl.float32)
        b = tl.load(bias_ptr + c).to(tl.float32)
        y = (xf - mean) * invstd * w + b
        tl.store(y_ptr + base + off, y)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.eps = eps
        self.group_norm = nn.GroupNorm(num_groups=num_features,
                                       num_channels=num_features,
                                       eps=eps, affine=affine)

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        eps = self.eps
        y = torch.empty_like(x)
        n_rows = N * C
        BLOCK = 32
        grid = (n_rows + BLOCK - 1) // BLOCK
        _gn_fused[(grid,)](x, self.group_norm.weight, self.group_norm.bias,
                           y, C, BLOCK, HW, eps)
        return y
