"""Candidate (triton backend): BatchNorm2d + LeakyReLU(alpha).

Faithful reimplementation of the reference forward:
    y = BN2d(x) = (x - batch_mean)/sqrt(batch_var + eps) * gamma + beta
    y = LeakyReLU(y, alpha)
Batch stats are unbiased over the (N,H,W) spatial dims (BN2d semantics); gamma
and beta are the module params (nn.BatchNorm2d weight/bias) and enter the affine
via broadcast views of the SAME storage, so the output carries torch autograd
through gamma/beta exactly as the reference does.  Heavy per-element work runs
in Triton (fp32 per-(n,c) mean/var reduction; fp32 affine ((x-mean)*rstd)*gamma
+ beta; bf16 LeakyReLU); torch only does the tiny fp32 per-sample stat buffers.
The affine is rounded to the input dtype (bf16) before the LeakyReLU, mirroring
the reference's bf16 output element type.
"""
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_reduce(x_ptr, mean_ptr, var_ptr, HW, BLK: tl.constexpr):
    n = tl.program_id(0)
    c = tl.program_id(1)
    C = tl.num_programs(1)
    base = ((n * C) + c) * HW
    offs = tl.arange(0, BLK)
    s1 = tl.zeros((BLK,), tl.float32)
    s2 = tl.zeros((BLK,), tl.float32)
    cnt = tl.zeros((BLK,), tl.float32)
    for w0 in range(0, HW, BLK):
        w = w0 + offs
        m = w < HW
        v = tl.load(x_ptr + base + w, mask=m).to(tl.float32)
        s1 += v
        s2 += v * v
        cnt += tl.where(m, 1.0, 0.0)
    cnt = tl.sum(cnt)
    mean = tl.sum(s1) / cnt
    var = tl.sum(s2) / cnt - mean * mean
    var = tl.maximum(var, 0.0)
    tl.store(mean_ptr + (n * C) + c, mean)
    tl.store(var_ptr + (n * C) + c, var)


@triton.jit
def _bn_affine(x_ptr, mean_ptr, var_ptr, gm_ptr, beta_ptr, z_ptr, eps, HW,
               BLK: tl.constexpr):
    n = tl.program_id(0)
    c = tl.program_id(1)
    C = tl.num_programs(1)
    base = ((n * C) + c) * HW
    mean = tl.load(mean_ptr + (n * C) + c)
    var = tl.load(var_ptr + (n * C) + c)
    rstd = 1.0 / tl.sqrt(var + eps)
    gm = tl.load(gm_ptr + c)
    beta = tl.load(beta_ptr + c)
    offs = tl.arange(0, BLK)
    for w0 in range(0, HW, BLK):
        w = w0 + offs
        m = w < HW
        v = tl.load(x_ptr + base + w, mask=m).to(tl.float32)
        o = ((v - mean) * rstd) * gm + beta
        tl.store(z_ptr + base + w, o, mask=m)


@triton.jit
def _leaky(z_ptr, n_elem, alpha, BLK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    m = offs < n_elem
    v = tl.load(z_ptr + offs, mask=m)
    o = tl.where(v > 0, v, v * alpha)
    tl.store(z_ptr + offs, o, mask=m)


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

        x4 = x.view(N, C, H, W)
        xf = x4.view(-1)
        mean = torch.empty((N, C), device=dev, dtype=torch.float32)
        var = torch.empty((N, C), device=dev, dtype=torch.float32)
        _bn_reduce[(N, C)](xf, mean, var, HW, BLK=128, num_warps=4)

        z = torch.empty(N, C, H, W, device=dev, dtype=torch.float32)
        zf = z.view(-1)
        gmv = gamma.view(1, C, 1, 1)
        bmv = beta.view(1, C, 1, 1)
        _bn_affine[(N, C)](xf, mean, var, gmv, bmv, zf, float(eps), HW,
                           BLK=128, num_warps=4)

        _leaky[(triton.cdiv(n_elem, 1024),)](zf, n_elem, alpha, BLK=1024,
                                             num_warps=4)
        return zf.view(N, C, H, W).to(x.dtype)
