import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Row-stats kernel.
#   One Triton program per (n, c) row of HW spatial elements.  With
#   num_groups == num_channels == C each (n, c) row owns a whole group, so the
#   group statistics reduce exactly to a single row reduction.
#   HW is a compile-time constant (tl.constexpr) -> fully unrolled arange.
# ---------------------------------------------------------------------------
@triton.jit
def _gn_row_stats(x_ptr, invstd_ptr, mean_ptr, HW: tl.constexpr, eps: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    base = r * HW
    x = tl.load(x_ptr + base + tl.arange(0, HW))
    xf = x.to(tl.float32)
    s = tl.sum(xf)
    s2 = tl.sum(xf * xf)
    mean = s / HW
    var = (s2 - HW * mean * mean) / (HW - 1)
    invstd = tl.rsqrt(var + eps)
    tl.store(invstd_ptr + r, invstd)
    tl.store(mean_ptr + r, mean)


# ---------------------------------------------------------------------------
# Affine + scale/shift apply kernel.
#   2D grid (n, c): each program loads the whole row vector, applies
#   (x - mean) * invstd * weight[c] + bias[c] and stores the row.  The row
#   vector (HW = 784) is loaded as a single vectorised tile -> vectorised
#   memory + vectorised math; HW is a compile-time constant.
# ---------------------------------------------------------------------------
@triton.jit
def _gn_apply(x_ptr, weight_ptr, bias_ptr, invstd_ptr, mean_ptr, y_ptr,
              C, HW: tl.constexpr):
    n = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64)
    r = n * C + c
    base = r * HW
    hw = tl.arange(0, HW)
    x = tl.load(x_ptr + base + hw).to(tl.float32)
    mean = tl.load(mean_ptr + r)
    invstd = tl.load(invstd_ptr + r)
    w = tl.load(weight_ptr + c).to(tl.float32)
    b = tl.load(bias_ptr + c).to(tl.float32)
    y = (x - mean) * invstd * w + b
    tl.store(y_ptr + base + hw, y.to(x_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.num_groups = num_features
        self.num_channels = num_features
        self.eps = eps
        self.affine = affine
        # Keep the exact reference parameter initialisation (randn(1) / zeros).
        self.group_norm = nn.GroupNorm(num_groups=num_features,
                                       num_channels=num_features,
                                       eps=eps, affine=affine)

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        eps = float(self.eps)
        weight = self.group_norm.weight
        bias = self.group_norm.bias

        y = torch.empty_like(x)
        dev = x.device
        n_rows = N * C
        invstd = torch.empty(n_rows, dtype=torch.float32, device=dev)
        mean = torch.empty(n_rows, dtype=torch.float32, device=dev)

        _gn_row_stats[(n_rows,)](x, invstd, mean, HW, eps)
        _gn_apply[(N, C)](x, weight, bias, invstd, mean, y, C, HW)
        return y
