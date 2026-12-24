"""Candidate (triton backend): BatchNorm2d(in-place) + LeakyReLU(alpha).

Faithful reimplementation of the reference forward:
    y = BN2d(x) = (x - batch_mean)/sqrt(batch_var+eps) * gamma + beta
    y = LeakyReLU(y, alpha)
Batch stats are unbiased over the (N,H,W) spatial dims (BN2d semantics), gamma
and beta come from the module and carry autograd exactly as the reference's
nn.BatchNorm2d weight/bias would.  The heavy per-element reduction (mean/var
per (n,c) and the fused normalize*gamma+beta + leaky write) runs in Triton;
torch is used only for the tiny scalar/buffer bookkeeping.
"""
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_reduce(x_ptr, mean_ptr, var_ptr, N, C, HW, eps, BLK: tl.constexpr):
    # program (n, c): reduce spatial HW elements of channel c of sample n
    n = tl.program_id(0)
    c = tl.program_id(1)
    base = ((n * C) + c) * HW
    offs = tl.arange(0, BLK)
    s1 = tl.zeros((BLK,), tl.float32)
    s2 = tl.zeros((BLK,), tl.float32)
    cnt = tl.zeros((BLK,), tl.float32)
    for w0 in range(0, HW, BLK):
        w = w0 + offs
        m = w < HW
        v = tl.load(x_ptr + base + w, mask=m).to(tl.float32)
        vm = tl.where(m, v, 0.0)
        s1 += vm
        s2 += vm * vm
        cnt += tl.where(m, 1.0, 0.0)
    cnt = tl.sum(cnt)
    mean = tl.sum(s1) / cnt
    var = tl.sum(s2) / cnt - mean * mean
    var = tl.maximum(var, 0.0)
    tl.store(mean_ptr + (n * C) + c, mean)
    tl.store(var_ptr + (n * C) + c, var)


@triton.jit
def _bn_apply(x_ptr, mean_ptr, var_ptr, gm_ptr, beta_ptr, y_ptr,
              N, C, HW, eps, BLK: tl.constexpr):
    # program (n, c): normalize spatial tile, apply affine, write to y
    n = tl.program_id(0)
    c = tl.program_id(1)
    base = ((n * C) + c) * HW
    mean = tl.load(mean_ptr + (n * C) + c).to(tl.float32)
    var = tl.load(var_ptr + (n * C) + c).to(tl.float32)
    rstd = 1.0 / tl.sqrt(var + eps)
    gm = tl.load(gm_ptr + c).to(tl.float32)
    beta = tl.load(beta_ptr + c).to(tl.float32)
    offs = tl.arange(0, BLK)
    for w0 in range(0, HW, BLK):
        w = w0 + offs
        m = w < HW
        v = tl.load(x_ptr + base + w, mask=m).to(tl.float32)
        o = (v - mean) * rstd * gm + beta
        tl.store(y_ptr + base + w, o, mask=m)


@triton.jit
def _leaky(y_ptr, n_elem, alpha, BLK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    m = offs < n_elem
    v = tl.load(y_ptr + offs, mask=m)
    o = tl.where(v > 0, v, v * alpha)
    tl.store(y_ptr + offs, o, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1, alpha=0.01):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features, eps, momentum)
        self.leakyrelu = nn.LeakyReLU(negative_slope=alpha)

    def forward(self, x):
        bn = self.batchnorm
        C = bn.num_features
        eps = bn.eps
        gamma = bn.weight
        beta = bn.bias
        alpha = self.leakyrelu.negative_slope

        x = x.contiguous()
        N, C_, H, W = x.shape
        HW = H * W
        n_elem = N * C_ * HW
        dev = x.device
        f32 = torch.float32

        mean = torch.empty((N, C), device=dev, dtype=f32)
        var = torch.empty((N, C), device=dev, dtype=f32)
        _bn_reduce[(N, C)](x, mean, var, N, C, HW, eps, BLK=128, num_warps=4)

        y = torch.empty_like(x)
        _bn_apply[(N, C)](x, mean, var, gamma, beta, y,
                          N, C, HW, eps, BLK=128, num_warps=4)
        _leaky[(triton.cdiv(n_elem, 1024),)](y, n_elem, alpha, BLK=1024, num_warps=4)
        return y
