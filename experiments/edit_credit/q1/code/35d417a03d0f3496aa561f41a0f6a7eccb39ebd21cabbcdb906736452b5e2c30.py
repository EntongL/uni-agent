import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused GroupNorm: one Triton program per (n, c) row, single kernel launch.
#   num_groups == num_channels == C, so each (n, c) row of HW spatial elements
#   is a whole GroupNorm group.  mean/var reduce over the row (HW is constexpr
#   so arange reaches the compiler); affine (weight[c], bias[c]) applied per-row.
@triton.jit
def _gn_fused(x_ptr, weight_ptr, bias_ptr, y_ptr, C, HW: tl.constexpr, eps: tl.constexpr):
    r = tl.program_id(0)
    n = r // C
    c = r - n * C
    base = r * HW
    off = tl.arange(0, HW)
    xf = tl.load(x_ptr + base + off).to(tl.float32)
    s = tl.sum(xf)
    s2 = tl.sum(xf * xf)
    mean = s / HW
    var = (s2 - HW * mean * mean) / (HW - 1)
    invstd = tl.rsqrt(var + eps)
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
        _gn_fused[(N * C,)](x, self.group_norm.weight, self.group_norm.bias,
                            y, C, HW, eps)
        return y
