import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nan_to_zero_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    x = tl.where(x != x, 0.0, x)
    tl.store(out_ptr + offs, x, mask=mask)


@triton.jit
def _group_norm_kernel(x_ptr, out_ptr, num_groups, height, width, eps,
                       channels, BLOCK: tl.constexpr):
    # x: [N, C, H, W]; each program handles one (n, group)
    pid = tl.program_id(0)
    n = pid // num_groups
    g = pid % num_groups
    # channels per group
    cpg = channels // num_groups
    c_start = g * cpg
    c_end = c_start + cpg
    # accumulate sum and sumsq over the group's spatial elements
    total = height * width
    sum_val = tl.zeros((), dtype=tl.float32)
    sumsq_val = tl.zeros((), dtype=tl.float32)
    for c in range(c_start, c_end):
        base = (n * channels + c) * total
        for off in range(0, total, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            m = idx < total
            v = tl.load(x_ptr + base + idx, mask=m, other=0.0)
            sum_val += tl.sum(v)
            sumsq_val += tl.sum(v * v)
    count = cpg * total
    mean = sum_val / count
    var = sumsq_val / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    # normalize
    for c in range(c_start, c_end):
        base = (n * channels + c) * total
        for off in range(0, total, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            m = idx < total
            v = tl.load(x_ptr + base + idx, mask=m, other=0.0)
            y = (v - mean) * rstd
            tl.store(out_ptr + base + idx, y, mask=m)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.channels = channels
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        cleaned = torch.empty_like(x)
        numel = x.numel()
        BLOCK1 = 1024
        grid1 = (triton.cdiv(numel, BLOCK1),)
        _nan_to_zero_kernel[grid1](x, cleaned, numel, BLOCK=BLOCK1)
        out = torch.empty_like(x)
        n = x.shape[0]
        h = x.shape[2]
        w = x.shape[3]
        grid2 = (n * self.num_groups,)
        _group_norm_kernel[grid2](cleaned, out, self.num_groups, h, w,
                                  self.eps, self.channels, BLOCK=1024)
        return out
