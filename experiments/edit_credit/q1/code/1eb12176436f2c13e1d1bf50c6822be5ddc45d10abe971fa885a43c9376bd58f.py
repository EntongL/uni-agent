import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# BatchNorm2d (training mode: batch statistics) + LeakyReLU, fused in Triton.
#
# NCHW input, x[n, c, h, w]. For each channel c:
#   mean_c = mean over (n, h, w) of x
#   var_c  = biased variance over (n, h, w)  (PyTorch BN uses biased var)
#   y = (x - mean_c) / sqrt(var_c + eps) * w[c] + b[c]
#   out = y if y >= 0 else alpha * y
#
# Kernel 1: per-channel sum and sum-of-squares reduction (one program per channel),
#           looping over n and hw in small 2D tiles to keep UB small.
# Kernel 2: elementwise affine + LeakyReLU.


@triton.jit
def _bn_reduce_kernel(
    X, SUM, SQSUM,
    C, HW,
    N,
    BLOCK_N: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    c = tl.program_id(0)
    acc_sum = tl.zeros((BLOCK_N, BLOCK_HW), dtype=tl.float32)
    acc_sq = tl.zeros((BLOCK_N, BLOCK_HW), dtype=tl.float32)
    n_stride = C * HW
    for nb in tl.range(0, N, BLOCK_N):
        n_idx = nb + tl.arange(0, BLOCK_N)
        nmask = n_idx < N
        for hb in tl.range(0, HW, BLOCK_HW):
            hw_idx = hb + tl.arange(0, BLOCK_HW)
            hwmask = hw_idx < HW
            offs = n_idx[:, None] * n_stride + c * HW + hw_idx[None, :]
            mask = nmask[:, None] & hwmask[None, :]
            x = tl.load(X + offs, mask=mask, other=0.0)
            x32 = x.to(tl.float32)
            acc_sum += x32
            acc_sq += x32 * x32
    s = tl.sum(acc_sum)
    q = tl.sum(acc_sq)
    tl.store(SUM + c, s)
    tl.store(SQSUM + c, q)


@triton.jit
def _bn_apply_kernel(
    X, SUM, SQSUM, W, B, Y,
    N, C, HW,
    eps, alpha,
    BLK: tl.constexpr,
):
    # linear index over N*C*HW
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    total = N * C * HW
    mask = offs < total

    # decompose: idx = n*(C*HW) + c*HW + hw
    hw = offs % HW
    nc = offs // HW
    c = nc % C

    cnt = N * HW
    s = tl.load(SUM + c, mask=mask)
    q = tl.load(SQSUM + c, mask=mask)
    mean = s / cnt
    var = q / cnt - mean * mean
    inv_std = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + c, mask=mask)
    b = tl.load(B + c, mask=mask)

    a = w * inv_std
    bb = b - mean * a

    x = tl.load(X + offs, mask=mask)
    y = x.to(tl.float32) * a + bb
    y = tl.where(y >= 0, y, alpha * y)
    tl.store(Y + offs, y.to(Y.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1, alpha=0.01):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features, eps, momentum)
        self.leakyrelu = nn.LeakyReLU(negative_slope=alpha)
        self.eps = eps
        self.alpha = alpha

    def forward(self, x):
        bn = self.batchnorm
        w = bn.weight
        b = bn.bias

        n, c, h, wd = x.shape
        hw = h * wd
        total = n * c * hw

        xc = x.contiguous()

        sum_buf = torch.empty(c, device=xc.device, dtype=torch.float32)
        sq_buf = torch.empty(c, device=xc.device, dtype=torch.float32)
        y = torch.empty_like(xc)

        # small 2D tile: 8 * 256 = 2048 elems/acc -> well within UB
        BLOCK_N = 8
        BLOCK_HW = 256
        grid1 = (c,)
        _bn_reduce_kernel[grid1](xc, sum_buf, sq_buf, c, hw, n,
                                 BLOCK_N=BLOCK_N, BLOCK_HW=BLOCK_HW)

        BLK = 1024
        grid2 = (triton.cdiv(total, BLK),)
        _bn_apply_kernel[grid2](xc, sum_buf, sq_buf, w, b, y,
                                n, c, hw, self.eps, self.alpha, BLK=BLK)
        return y
