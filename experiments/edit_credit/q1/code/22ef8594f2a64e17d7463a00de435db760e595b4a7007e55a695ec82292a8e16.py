import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batchnorm_kernel(X, OUT, WEIGHT, BIAS, N, HW, C, eps, BLOCK_HW: tl.constexpr):
    # X: [N, C, HW], OUT: [N, C, HW]
    c = tl.program_id(0)
    n = tl.program_id(1)
    base = (n * C + c) * HW
    # compute mean/var over HW for this (n, c)
    offs = tl.arange(0, BLOCK_HW)
    mask = offs < HW
    x = tl.load(X + base + offs, mask=mask, other=0.0)
    mean = tl.sum(x) / HW
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc) / HW
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(WEIGHT + c)
    b = tl.load(BIAS + c)
    y = xc * rstd * w + b
    tl.store(OUT + base + offs, y, mask=mask)


@triton.jit
def _cat_copy_kernel(X1, X2, OUT, N, HW, C1, C2, BLOCK: tl.constexpr):
    # OUT layout: [N, C1+C2, HW]
    n = tl.program_id(0)
    c = tl.program_id(1)
    hw_block = tl.program_id(2)
    if c < C1:
        src = X1 + (n * C1 + c) * HW
    else:
        src = X2 + (n * C2 + (c - C1)) * HW
    dst = OUT + (n * (C1 + C2) + c) * HW
    start = hw_block * BLOCK
    offs = start + tl.arange(0, BLOCK)
    mask = offs < HW
    x = tl.load(src + offs, mask=mask, other=0.0)
    tl.store(dst + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.eps = 1e-5
        self.register_buffer('w1', torch.ones(num_features1))
        self.register_buffer('b1', torch.zeros(num_features1))
        self.register_buffer('w2', torch.ones(num_features2))
        self.register_buffer('b2', torch.zeros(num_features2))

    def forward(self, x1, x2):
        N = x1.shape[0]
        C1 = x1.shape[1]
        C2 = x2.shape[1]
        HW = x1.shape[2] * x1.shape[3]
        out = torch.empty((N, C1 + C2, HW), device=x1.device, dtype=x1.dtype)
        y1 = torch.empty_like(x1)
        y2 = torch.empty_like(x2)

        BLOCK_HW = 1024
        grid1 = (C1, N)
        _batchnorm_kernel[grid1](x1, y1, self.w1, self.b1, N, HW, C1, self.eps,
                                 BLOCK_HW=BLOCK_HW)
        grid2 = (C2, N)
        _batchnorm_kernel[grid2](x2, y2, self.w2, self.b2, N, HW, C2, self.eps,
                                 BLOCK_HW=BLOCK_HW)

        BLOCK = 512
        hw_blocks = (HW + BLOCK - 1) // BLOCK
        grid3 = (N, C1 + C2, hw_blocks)
        _cat_copy_kernel[grid3](y1, y2, out, N, HW, C1, C2, BLOCK=BLOCK)
        return out
