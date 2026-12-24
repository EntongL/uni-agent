import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_reduce_kernel(
    x, ssum, ssq,
    B, C, H, W, D, s,
    BPD: tl.constexpr,
):
    c = tl.program_id(0)
    cell = tl.program_id(1)

    # decompose cell -> (h,w,d) in [0,H*W*D)
    wd = W * D
    d = cell % D
    rem = (cell - d) // D
    w = rem % W
    h = (rem - w) // W

    # offs = b*(H*W*D) + ih*(W*D) + iw*D + id
    offs = tl.arange(0, BPD)
    remb = offs % B
    rem2 = (offs - remb * B) % wd
    remq = (offs - remb * B) - rem2
    ih = remq // wd
    iw = rem2 % D
    id_ = rem2 - iw * D

    # invariant: out[b,c,h,w,k]=in[b+c,c,h,w,k+c]
    # sum_c sum over (b,h,w,k) in[b+c,c,h,w,(k-c)%D] = sum in[b',c,h,w,d']
    # per program (c,h,w,d): b' = (b+c)%B ; ih=h ; iw=w ; id=(d-c)%D
    base = c * (H * wd) + (h * wd + w * D + d)
    ptrs = x + base + remb * (H * wd) + (ih * wd + iw * D) + (d - c) % D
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
    wd = W * D
    i2 = c // wd
    rem = c - i2 * wd
    j2 = rem // D
    k2 = rem - j2 * D
    i2 = (i2 + s) % H
    j2 = (j2 + s) % W
    k2 = (k2 + s) % D

    n = B * H * W * D
    mean = tl.load(ssum + c) / n
    im2 = tl.load(ssq + c) / n
    rstd = tl.rsqrt(im2 - mean * mean + eps)
    a = tl.load(g + c) * rstd
    bb = tl.load(b + c) - mean * a

    for b in range(0, B):
        for h in range(0, H):
            for w in range(0, W):
                bsrc = (c + b) % B
                dsrc = (c - b - h - w) % D
                base = c * (H * wd) + b * (H * wd) + ((h * wd + w * D + dsrc)) + (i2 * wd + j2 * D + k2)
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
        ncells = H * W * D
        BPR = max(1, min(16384, (C * ncells) // BPD))
        grid_r = (C, (ncells + BPR - 1) // BPR)
        _bn_reduce_kernel[grid_r](x, ssum, ssq, B, C, H, W, D, self.roll_amount, BPD)
        BN = max(1, triton.next_power_of_2(D))
        _bn_apply_kernel[(C,)](x, rm, rv, g, b, ssum, ssq, B, C, H, W, D, self.roll_amount, eps, momentum, BN)
        return x
