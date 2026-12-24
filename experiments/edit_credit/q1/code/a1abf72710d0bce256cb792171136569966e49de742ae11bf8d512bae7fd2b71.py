import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Row-stats kernel.  num_groups == num_channels == C, so each (n, c) row of HW
# spatial elements is a whole GroupNorm group; the group statistics reduce to a
# single row reduction.  HW is a compile-time constant (constexpr).  The
# reciprocal square root is computed as exp(-0.5 * log(var + eps)) instead of
# tl.rsqrt, because on the NPU Triton backend rsqrt lowers to a reciprocal-
# sqrt instruction that can abort at launch; log/exp are standard libm ops.
# ---------------------------------------------------------------------------
@triton.jit
def _gn_row_stats(x_ptr, invstd_ptr, mean_ptr, HW: tl.constexpr, eps: tl.constexpr):
    r = tl.program_id(0)
    base = r * HW
    off = tl.arange(0, HW)
    xf = tl.load(x_ptr + base + off).to(tl.float32)
    s = tl.sum(xf)
    s2 = tl.sum(xf * xf)
    mean = s / HW
    var = (s2 - HW * mean * mean) / (HW - 1)
    varp = var + eps
    invstd = tl.exp(-0.5 * tl.log(varp))
    tl.store(invstd_ptr + r, invstd)
    tl.store(mean_ptr + r, mean)


# ---------------------------------------------------------------------------
# Apply kernel.  2D grid (n, c): load the (n, c) row, apply
# (x - mean) * invstd * weight[c] + bias[c], store the row.  HW is constexpr.
# ---------------------------------------------------------------------------
@triton.jit
def _gn_apply(x_ptr, weight_ptr, bias_ptr, invstd_ptr, mean_ptr, y_ptr,
              C, HW: tl.constexpr):
    n = tl.program_id(0)
    c = tl.program_id(1)
    r = n * C + c
    base = r * HW
    off = tl.arange(0, HW)
    xf = tl.load(x_ptr + base + off).to(tl.float32)
    mean = tl.load(mean_ptr + r)
    invstd = tl.load(invstd_ptr + r)
    w = tl.load(weight_ptr + c).to(tl.float32)
    b = tl.load(bias_ptr + c).to(tl.float32)
    y = (xf - mean) * invstd * w + b
    tl.store(y_ptr + base + off, y)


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
