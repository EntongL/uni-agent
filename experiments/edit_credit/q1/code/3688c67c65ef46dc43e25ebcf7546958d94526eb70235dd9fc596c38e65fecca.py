import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x, y, B, C, H, W, D, s, BPD: tl.constexpr):
    # y[b,c,i,j,k] = x[(b+s)%B, c, (i+s)%H, (j+s)%W, (k+s)%D]   (torch.roll shift +s)
    c = tl.program_id(0)
    b = tl.program_id(1)
    offs = tl.arange(0, BPD)
    remi = offs % H
    rem2 = (offs - remi * H) // H
    remj = rem2 % W
    rem3 = rem2 - remj * W
    remk = rem3 % D
    rem4 = rem3 - remk * D
    ih = (remi + s) % H
    ij = (remj + s) % W
    ik = (remk + s) % D
    bsrc = (b + s) % B
    base = c * (H * W * D)
    dst = y + base + b * (H * W * D) + offs * D
    src = x + base + bsrc * (H * W * D) + (ih * W * D + ij * D + ik) + rem4 * (H * W * D)
    tl.store(dst, tl.load(src))


@triton.jit
def _mean_kernel(x, ssum, ssq, B, H, W, D, s, BPD: tl.constexpr):
    # mean_c = (1/N) * sum_{h,w,k} x[b+s, c, h, w, k+s]   (exact; equals roll channel-sum)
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
def _affine_kernel(y, x, rm, rv, g, b, ssum, ssq, B, H, W, D, eps, momentum, BPD: tl.constexpr):
    c = tl.program_id(0)
    cell = tl.program_id(1)
    wd = W * D
    d = cell % D
    rem = (cell - d) // wd
    w = rem % W
    h = (rem - w) // W
    n = B * H * W * D
    mean = tl.load(ssum + c) / n
    im2 = tl.load(ssq + c) / n
    rstd = tl.rsqrt(im2 - mean * mean + eps)
    a = tl.load(g + c) * rstd
    bb = tl.load(b + c) - mean * a
    offs = tl.arange(0, BPD)
    remb = offs % B
    rem2 = (offs - remb * B) % wd
    q2 = (offs - remb * B) - rem2
    ih = q2 // wd
    iw = rem2 % D
    idd = rem2 - iw * D
    base = c * (H * wd) + (h * wd + w * D + d)
    dst = x + base + remb * (H * wd) + (ih * wd + iw * D) + idd
    v = tl.load(y + base + remb * (H * wd) + (ih * wd + iw * D) + idd)
    tl.store(dst, v * a + bb)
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
        y = torch.empty_like(x)
        ssum = torch.zeros(C, dtype=x.dtype, device=dev)
        ssq = torch.zeros(C, dtype=x.dtype, device=dev)
        BPD = 256
        ncells = H * W * D
        BPR = max(1, min(16384, (C * ncells) // BPD))
        _roll_kernel[(C, B)](x, y, B, C, H, W, D, self.roll_amount, BPD)
        _mean_kernel[(C, (ncells + BPR - 1) // BPR)](x, ssum, ssq, B, H, W, D, self.roll_amount, BPD)
        _affine_kernel[(C, (ncells + BPR - 1) // BPR)](y, x, rm, rv, g, b, ssum, ssq, B, H, W, D, eps, momentum, BPD)
        return x
