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
# Two-stage coalesced reduction + one elementwise apply:
#   K1: one program per (c, n) over the contiguous HW plane -> partial sum/sqsum
#       (fully coalesced 1D reads; N*C programs).
#   K2: one program per c reduces the N partials -> channel mean/var (tiny).
#   K3: elementwise affine + LeakyReLU over the whole tensor (coalesced 1D).


@triton.jit
def _bn_partial_kernel(
    X, PSUM, PSQ,
    C, HW,
    BLK: tl.constexpr,
):
    # program (c, n) -> contiguous plane of HW floats at n*(C*HW) + c*HW
    c = tl.program_id(0)
    n = tl.program_id(1)
    base = n * (C * HW) + c * HW
    acc_sum = tl.zeros((BLK,), dtype=tl.float32)
    acc_sq = tl.zeros((BLK,), dtype=tl.float32)
    for hb in tl.range(0, HW, BLK):
        offs = hb + tl.arange(0, BLK)
        mask = offs < HW
        x = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float32)
        acc_sum += x
        acc_sq += x * x
    tl.store(PSUM + n * C + c, tl.sum(acc_sum))
    tl.store(PSQ + n * C + c, tl.sum(acc_sq))


@triton.jit
def _bn_channel_kernel(
    PSUM, PSQ, SUM, SQSUM,
    N, C,
    BLK: tl.constexpr,
):
    c = tl.program_id(0)
    acc_sum = tl.zeros((BLK,), dtype=tl.float32)
    acc_sq = tl.zeros((BLK,), dtype=tl.float32)
    for nb in tl.range(0, N, BLK):
        n_idx = nb + tl.arange(0, BLK)
        mask = n_idx < N
        s = tl.load(PSUM + n_idx * C + c, mask=mask, other=0.0)
        q = tl.load(PSQ + n_idx * C + c, mask=mask, other=0.0)
        acc_sum += s
        acc_sq += q
    tl.store(SUM + c, tl.sum(acc_sum))
    tl.store(SQSUM + c, tl.sum(acc_sq))


@triton.jit
def _bn_apply_kernel(
    X, SUM, SQSUM, W, B, Y,
    N, C, HW,
    eps, alpha,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    total = N * C * HW
    mask = offs < total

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
        dev = xc.device

        psum = torch.empty(n * c, device=dev, dtype=torch.float32)
        psq = torch.empty(n * c, device=dev, dtype=torch.float32)
        sum_buf = torch.empty(c, device=dev, dtype=torch.float32)
        sq_buf = torch.empty(c, device=dev, dtype=torch.float32)
        y = torch.empty_like(xc)

        # K1: partials over contiguous HW plane per (c, n)
        BLK1 = 1024
        grid1 = (c, n)
        _bn_partial_kernel[grid1](xc, psum, psq, c, hw, BLK=BLK1)

        # K2: reduce N partials per channel
        BLK2 = 128
        grid2 = (c,)
        _bn_channel_kernel[grid2](psum, psq, sum_buf, sq_buf, n, c, BLK=BLK2)

        # K3: elementwise affine + LeakyReLU
        BLK3 = 1024
        grid3 = (triton.cdiv(total, BLK3),)
        _bn_apply_kernel[grid3](xc, sum_buf, sq_buf, w, b, y,
                                n, c, hw, self.eps, self.alpha, BLK=BLK3)
        return y
