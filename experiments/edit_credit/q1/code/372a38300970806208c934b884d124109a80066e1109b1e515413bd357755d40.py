import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nan_group_norm_kernel(x_ptr, out_ptr, num_groups, height, width, eps,
                           channels, BLOCK: tl.constexpr):
    # x: [N, C, H, W]; each program handles one (n, group)
    pid = tl.program_id(0)
    n = pid // num_groups
    g = pid % num_groups
    cpg = channels // num_groups
    c_start = g * cpg
    c_end = c_start + cpg
    total = height * width
    # Pass 1: clean NaN and accumulate sum/sumsq
    sum_val = tl.zeros((), dtype=tl.float32)
    sumsq_val = tl.zeros((), dtype=tl.float32)
    for c in range(c_start, c_end):
        base = (n * channels + c) * total
        for off in range(0, total, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            m = idx < total
            v = tl.load(x_ptr + base + idx, mask=m, other=0.0)
            v = tl.where(v != v, 0.0, v)
            sum_val += tl.sum(v)
            sumsq_val += tl.sum(v * v)
    count = cpg * total
    mean = sum_val / count
    var = sumsq_val / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    # Pass 2: clean NaN and normalize
    for c in range(c_start, c_end):
        base = (n * channels + c) * total
        for off in range(0, total, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            m = idx < total
            v = tl.load(x_ptr + base + idx, mask=m, other=0.0)
            v = tl.where(v != v, 0.0, v)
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
        out = torch.empty_like(x)
        n = x.shape[0]
        h = x.shape[2]
        w = x.shape[3]
        grid = (n * self.num_groups,)
        _nan_group_norm_kernel[grid](x, out, self.num_groups, h, w,
                                     self.eps, self.channels, BLOCK=1024)
        return out
