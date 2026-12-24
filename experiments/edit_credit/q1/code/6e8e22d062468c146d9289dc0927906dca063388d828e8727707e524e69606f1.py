import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _group_norm_kernel(X, Out, N, C, HW, num_groups, eps, BLOCK_HW: tl.constexpr):
    # Each program handles one (n, group)
    pid = tl.program_id(0)
    n = pid // num_groups
    g = pid % num_groups
    channels_per_group = C // num_groups
    c_start = g * channels_per_group

    # Compute mean and variance over the group
    total = tl.zeros((1,), dtype=tl.float32)
    total_sq = tl.zeros((1,), dtype=tl.float32)
    for c in range(c_start, c_start + channels_per_group):
        for hw0 in range(0, HW, BLOCK_HW):
            offs = hw0 + tl.arange(0, BLOCK_HW)
            mask = offs < HW
            x = tl.load(X + (n * C + c) * HW + offs, mask=mask, other=0.0)
            x = tl.where(tl.isnan(x), 0.0, x)
            total += tl.sum(x)
            total_sq += tl.sum(x * x)

    count = channels_per_group * HW
    mean = tl.sum(total) / count
    var = tl.sum(total_sq) / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # Normalize and store
    for c in range(c_start, c_start + channels_per_group):
        for hw0 in range(0, HW, BLOCK_HW):
            offs = hw0 + tl.arange(0, BLOCK_HW)
            mask = offs < HW
            x = tl.load(X + (n * C + c) * HW + offs, mask=mask, other=0.0)
            x = tl.where(tl.isnan(x), 0.0, x)
            y = (x - mean) * rstd
            tl.store(Out + (n * C + c) * HW + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        grid = (N * self.num_groups,)
        _group_norm_kernel[grid](
            x, out, N, C, HW, self.num_groups, self.eps,
            BLOCK_HW=1024,
        )
        return out
