import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_kernel(
    x, ssum, ssq,
    B, H, W, D, s,
    BPD: tl.constexpr,
):
    # channel c : mean = (1/N) * sum_{h,w,k} x[b+s, c, h, w, k+s]  (exact, s-independent)
    c = tl.program_id(0)
    cell = tl.program_id(1)
    wd = W * D
    d = cell % D
    rem = (cell - d) // wd
    w = rem % W
    h = (rem - w) // W
    offs = tl.arange(0, BPD)
    remb = offs % B
    remq = (offs - remb * B) % wd
    q2 = (offs - remb * B) - remq
    ih = q2 // wd
    iw = remq % D
    idd = remq - iw * D
    b = (c + remb) % B
    dd = (d - c) % D
    base = c * (H * wd) + (h * wd + w * D + d)
    ptrs = x + base + remb * (H * wd) + (ih * wd + iw * D) + dd
    v = tl.load(ptrs)
    tl.atomic_add(ssum + c, tl.sum(v))
    tl.atomic_add(ssq + c, tl.sum(v * v))


@triton.jit
def _apply_kernel(
    x, rm, rv, g, b, ssum, ssq,
    B, C, H, W, D, s, eps, momentum,
    BN: tl.constexpr,
):
    # out[b,c,i,j,k] = in[b+s,c,(i+s)%H,(j+s)%W,(k+s)%D]  (torch.roll) ; affine per c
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
        grid_m = (C, (ncells + BPR - 1) // BPR)
        _mean_kernel[grid_m](x, ssum, ssq, B, H, W, D, self.roll_amount, BPD)
        BN = max(1, triton.next_power_of_2(D))
        _apply_kernel[(C,)](x, rm, rv, g, b, ssum, ssq, B, C, H, W, D, self.roll_amount, eps, momentum, BN)
        return x
