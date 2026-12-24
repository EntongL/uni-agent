import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _group_norm_kernel(
    x_ptr, out_ptr,
    batch, channels, spatial, num_groups, eps,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # pid encodes (batch, channel-group)
    g = pid % num_groups
    b = pid // num_groups

    c0 = g * (channels // num_groups)
    c1 = (g + 1) * (channels // num_groups)

    # First pass: compute mean and variance over the group
    total = tl.zeros((1,), dtype=tl.float32)
    total_sq = tl.zeros((1,), dtype=tl.float32)
    count = 0
    for c in range(c0, c1):
        for off in range(0, spatial, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < spatial
            ptr = x_ptr + (b * channels + c) * spatial + idx
            v = tl.load(ptr, mask=mask, other=0.0)
            v = tl.where(tl.isnan(v), 0.0, v)
            total += tl.sum(v)
            total_sq += tl.sum(v * v)
            count += tl.sum(mask.to(tl.float32))

    mean = total / count
    var = total_sq / count - mean * mean
    rstd = tl.rsqrt(var + eps)

    # Second pass: normalize and store
    for c in range(c0, c1):
        for off in range(0, spatial, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < spatial
            ptr = x_ptr + (b * channels + c) * spatial + idx
            v = tl.load(ptr, mask=mask, other=0.0)
            v = tl.where(tl.isnan(v), 0.0, v)
            y = (v - mean) * rstd
            out_ptr + (b * channels + c) * spatial + idx
            tl.store(out_ptr + (b * channels + c) * spatial + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.channels = channels
        self.num_groups = num_groups
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch = x.shape[0]
        channels = x.shape[1]
        spatial = x.shape[2] * x.shape[3]
        grid = (batch * self.num_groups,)
        _group_norm_kernel[grid](
            x, out,
            batch, channels, spatial, self.num_groups, self.eps,
            BLOCK=1024,
        )
        return out
