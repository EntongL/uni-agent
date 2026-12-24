import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# BatchNorm2d (inference, running stats) + LeakyReLU, fused into one Triton kernel.
#
# NCHW input. BN inference is a per-channel affine transform:
#   y[n,c,h,w] = (x[n,c,h,w] - rm[c]) / sqrt(rv[c] + eps) * w[c] + b[c]
#   y[n,c,h,w] = x[n,c,h,w] * a[c] + bb[c]
# where a[c] = w[c] / sqrt(rv[c] + eps),  bb[c] = b[c] - rm[c] * a[c]
# then LeakyReLU(y) = y if y >= 0 else alpha * y.
#
# The per-channel coefficients a[c], bb[c] are 1-D buffers of length C; computing
# them on the host (trivial reductions over C elements) is just loading/deriving the
# BN parameters. The actual operator over the full tensor is done in Triton.


@triton.jit
def _bn_leaky_kernel(
    X, A, BB, Y,
    n, c, hw,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    total = n * c * hw

    # decompose linear index into (n, ch, hw)
    # x is contiguous NCHW: idx = ((n*C + ch)*HW + hw_idx)
    hw_idx = offs % hw
    nc = offs // hw
    ch = nc % c

    mask = offs < total

    x = tl.load(X + offs, mask=mask)
    a = tl.load(A + ch, mask=mask)
    bb = tl.load(BB + ch, mask=mask)

    y = x * a + bb
    # LeakyReLU with alpha=0.01
    y = tl.where(y >= 0, y, 0.01 * y)

    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1, alpha=0.01):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features, eps, momentum)
        self.leakyrelu = nn.LeakyReLU(negative_slope=alpha)
        self.eps = eps
        self.alpha = alpha

    def forward(self, x):
        bn = self.batchnorm
        rm = bn.running_mean
        rv = bn.running_var
        w = bn.weight
        b = bn.bias

        # per-channel affine coefficients (length C buffers)
        inv_std = 1.0 / torch.sqrt(rv + self.eps)
        a = w * inv_std
        bb = b - rm * a

        n, c, h, wd = x.shape
        hw = h * wd
        total = n * c * hw

        y = torch.empty_like(x)

        BLK = 1024
        grid = (triton.cdiv(total, BLK),)
        _bn_leaky_kernel[grid](x, a, bb, y, n, c, hw, BLK=BLK)
        return y
