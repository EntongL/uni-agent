import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _group_norm_kernel(X, Out, N, C, HW, num_groups, eps, BLOCK: tl.constexpr):
    # Total number of (n, group) work units
    total_units = N * num_groups
    num_progs = tl.num_programs(0)

    for unit in range(tl.program_id(0), total_units, num_progs):
        n = unit // num_groups
        g = unit % num_groups

        c_start = g * (C // num_groups)
        c_end = c_start + (C // num_groups)

        # Compute mean and variance over the group
        total = tl.zeros((1,), dtype=tl.float32)
        total_sq = tl.zeros((1,), dtype=tl.float32)
        count = 0
        for c in range(c_start, c_end):
            offs = tl.arange(0, BLOCK)
            mask = offs < HW
            x = tl.load(X + (n * C + c) * HW + offs, mask=mask, other=0.0)
            x = tl.where((x != x), 0.0, x)
            total += tl.sum(x)
            total_sq += tl.sum(x * x)
            count += HW

        mean = total / count
        var = total_sq / count - mean * mean
        rstd = tl.math.rsqrt(var + eps)

        # Normalize and store
        for c in range(c_start, c_end):
            offs = tl.arange(0, BLOCK)
            mask = offs < HW
            x = tl.load(X + (n * C + c) * HW + offs, mask=mask, other=0.0)
            x = tl.where((x != x), 0.0, x)
            y = (x - mean) * rstd
            tl.store(Out + (n * C + c) * HW + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        HW = H * W
        BLOCK = max(HW, 16)
        grid = (256,)
        _group_norm_kernel[grid](
            x, out, N, C, HW, self.num_groups, self.eps, BLOCK=BLOCK
        )
        return out
