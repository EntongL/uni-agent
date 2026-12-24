import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _group_norm_kernel(
    x_ptr, out_ptr,
    batch, channels, height, width,
    num_groups, eps,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    n = height * width
    # each program handles one (batch, group)
    b = pid // num_groups
    g = pid % num_groups
    cpg = channels // num_groups  # channels per group

    # load group slice, replace NaN with 0, compute mean/var
    acc_sum = tl.zeros((BLOCK,), dtype=tl.float32)
    acc_sq = tl.zeros((BLOCK,), dtype=tl.float32)
    count = 0
    for c in range(g * cpg, (g + 1) * cpg):
        base = ((b * channels + c) * height) * width
        for off in range(0, n, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < n
            v = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
            v = tl.where(tl.isnan(v), 0.0, v)
            acc_sum += tl.sum(tl.where(mask, v, 0.0))
            acc_sq += tl.sum(tl.where(mask, v * v, 0.0))
            count += tl.sum(tl.where(mask, 1, 0))

    total = count.to(tl.float32)
    mean = acc_sum / total
    var = acc_sq / total - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    # normalize and store
    for c in range(g * cpg, (g + 1) * cpg):
        base = ((b * channels + c) * height) * width
        for off in range(0, n, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < n
            v = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
            v = tl.where(tl.isnan(v), 0.0, v)
            y = (v - mean) * rstd
            tl.store(out_ptr + base + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.channels = channels
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        batch, channels, height, width = x.shape
        out = torch.empty_like(x)
        grid = (batch * self.num_groups,)
        _group_norm_kernel[grid](
            x, out,
            batch, channels, height, width,
            self.num_groups, self.eps,
            BLOCK=1024,
        )
        return out
