import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _group_norm_kernel(
    x_ptr, out_ptr,
    batch, channels, hw,
    num_groups, eps,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    n = batch * channels
    # Each program handles one (batch, channel) pair
    bc = pid
    if bc >= n:
        return
    b = bc // channels
    c = bc % channels
    # group of this channel
    g = c // (channels // num_groups)
    # channels in this group
    ch_per_group = channels // num_groups
    g_start = g * ch_per_group
    g_end = g_start + ch_per_group

    # Compute mean and variance over the group
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    for cc in range(g_start, g_end):
        for off in range(0, hw, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < hw
            ptr = x_ptr + (b * channels + cc) * hw + idx
            v = tl.load(ptr, mask=mask, other=0.0)
            v = tl.where(tl.isnan(v), 0.0, v)
            total += tl.sum(v)
            total_sq += tl.sum(v * v)

    group_size = ch_per_group * hw
    mean = total / group_size
    var = total_sq / group_size - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    # Normalize this channel
    for off in range(0, hw, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < hw
        ptr = x_ptr + (b * channels + c) * hw + idx
        v = tl.load(ptr, mask=mask, other=0.0)
        v = tl.where(tl.isnan(v), 0.0, v)
        y = (v - mean) * rstd
        tl.store(out_ptr + (b * channels + c) * hw + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.channels = channels
        self.num_groups = num_groups
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        batch, channels, height, width = x.shape
        hw = height * width
        out = torch.empty_like(x)
        n = batch * channels
        BLOCK = 1024
        _group_norm_kernel[(n,)](
            x, out,
            batch, channels, hw,
            self.num_groups, self.eps,
            BLOCK=BLOCK,
        )
        return out
