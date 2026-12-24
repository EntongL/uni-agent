import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_reduce_kernel(
    x, ssum, ssq,
    B, C, H, W, D, s,
    BPD,
):
    c = tl.program_id(0)
    grp = tl.program_id(1)
    WD = W * D
    i2 = grp // WD
    rem = grp - i2 * WD
    j2 = rem // D
    k2 = rem - j2 * D
    i2 = (i2 + s) % H
    j2 = (j2 + s) % W
    k2 = (k2 + s) % D
    cbase = c * (H * WD)
    rowstride = H * WD
    offs = tl.arange(0, BPD)
    remb = offs % B
    remq = (offs - remb * B) % WD
    q3 = (offs - remb * B) - remq
    h = q3 // WD
    rem4 = q3 - h * WD
    w = rem4 // D
    d = rem4 - w * D
    bsrc = (c + remb) % B
    base = cbase + ((i2 * W + j2) * D + k2)
    ptrs = x + base + remb * rowstride + (h * W + w) * D + d
    v = tl.load(ptrs)
    tl.atomic_add(ssum + c, tl.sum(v))
    tl.atomic_add(ssq + c, tl.sum(v * v))


@triton.jit
def _bn_apply_kernel(
    x, rm, rv, g, b, ssum, ssq,
    B, C, H, W, D, s, eps, momentum,
    BN: tl.constexpr,
):
    c = tl.program_id(0)
    offs = tl.arange(0, BN)
    WD = W * D
    i2 = c // WD
    rem = c - i2 * WD
    j2 = rem // D
    k2 = rem - j2 * D
    i2 = (i2 + s) % H
    j2 = (j2 + s) % W
    k2 = (k2 + s) % D
    n = B * H * W * D
    mean = tl.load(ssum + c) / n
    im2 = tl.load(ssq + c) / n
    rstd = tl.rsqrt(im2 - mean * mean + eps)
    gcv = tl.load(g + c)
    bcv = tl.load(b + c)
    a = gcv * rstd
    bb = bcv - mean * a
    cbase = c * (H * WD)
    rowstride = H * WD
    i2c = i2 * W + j2
    i2cD = i2c * D + k2
    for b in range(0, B):
        for h in range(0, H):
            for w in range(0, W):
                bsrc = (c + b) % B
                dsrc = (c - b - h - w) % D
                base = cbase + b * rowstride + ((h * W + w) * D + dsrc) + i2cD
                v = tl.load(x + base + offs)
                tl.store(x + base + offs, v * a + bb)
    rmv = tl.load(rm + c)
    rvv = tl.load(rv + c)
    nrm = rmv + momentum * (mean - rmv)
    nrvar = rvv + momentum * (im2 - nrm * nrm)
    tl.store(rm + c, nrm)
    tl.store(rv + c, nrvar)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.batchnorm = nn.BatchNorm3d(num_features)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W, D = x.shape
        eps = self.batchnorm.eps
        momentum = self.batchnorm.momentum
        rm = self.batchnorm.running_mean
        rv = self.batchnorm.running_var
        g = self.batchnorm.weight
        b = self.batchnorm.bias
        dev = x.device
        ssum = torch.zeros(C, dtype=x.dtype, device=dev)
        ssq = torch.zeros(C, dtype=x.dtype, device=dev)
        BPD = 256
        ngrp = H * W * D
        BPR = max(1, min(16384, (C * ngrp) // BPD))
        grid_r = (C, (ngrp + BPR - 1) // BPR)
        _bn_reduce_kernel[grid_r](x, ssum, ssq, B, C, H, W, D, self.roll_amount, BPD)
        BN = max(1, triton.next_power_of_2(D))
        _bn_apply_kernel[(C,)](x, rm, rv, g, b, ssum, ssq, B, C, H, W, D, self.roll_amount, eps, momentum, BN)
        return x
