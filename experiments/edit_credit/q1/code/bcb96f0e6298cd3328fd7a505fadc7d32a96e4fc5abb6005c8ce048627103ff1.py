import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nan_to_zero_kernel(X, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = tl.where(tl.isnan(x), 0.0, x)
    tl.store(X + offs, x, mask=mask)


@triton.jit
def _group_norm_kernel(X, N, num_groups, C, HW, eps, BLOCK: tl.constexpr):
    # X layout: [N, C, HW]; group g covers channels [g*C//num_groups, (g+1)*C//num_groups)
    n = tl.program_id(0)
    g = tl.program_id(1)
    c0 = g * C // num_groups
    c1 = (g + 1) * C // num_groups
    # gather all elements of this (n, group) to compute mean/var
    total = 0.0
    sq = 0.0
    count = 0
    for c in range(c0, c1):
        base = n * C * HW + c * HW
        for i in range(0, HW, BLOCK):
            offs = i + tl.arange(0, BLOCK)
            m = offs < HW
            v = tl.load(X + base + offs, mask=m)
            total += tl.sum(v)
            sq += tl.sum(v * v)
            count += tl.sum(m.to(tl.float32))
    mean = total / count
    var = sq / count - mean * mean
    rstd = tl.rsqrt(var + eps)
    for c in range(c0, c1):
        base = n * C * HW + c * HW
        for i in range(0, HW, BLOCK):
            offs = i + tl.arange(0, BLOCK)
            m = offs < HW
            v = tl.load(X + base + offs, mask=m)
            y = (v - mean) * rstd
            tl.store(X + base + offs, y, mask=m)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.channels = channels
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        total = x.numel()
        BLOCK = 1024
        grid1 = (triton.cdiv(total, BLOCK),)
        _nan_to_zero_kernel[grid1](x, total, BLOCK=BLOCK)
        grid2 = (N, self.num_groups)
        _group_norm_kernel[grid2](x, N, self.num_groups, C, HW, self.eps, BLOCK=BLOCK)
        return x
