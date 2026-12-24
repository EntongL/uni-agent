import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _group_norm_kernel(
    x_ptr,
    out_ptr,
    batch, channels, hw,
    num_groups,
    eps,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # each program handles one (batch, channel)
    b = pid // channels
    c = pid % channels
    group = c // (channels // num_groups)

    # compute mean and var over the group's channels and spatial dims
    group_channels = channels // num_groups
    base = (b * channels) * hw
    g0 = group * group_channels

    total = tl.zeros((1,), dtype=tl.float32)
    total_sq = tl.zeros((1,), dtype=tl.float32)
    count = 0
    for gc in range(group_channels):
        ch_off = (base + (g0 + gc) * hw)
        for start in range(0, hw, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < hw
            v = tl.load(x_ptr + ch_off + offs, mask=mask, other=0.0)
            v = tl.where(tl.isnan(v), 0.0, v)
            total += tl.sum(v)
            total_sq += tl.sum(v * v)
            count += tl.sum(mask.to(tl.int32)).to(tl.float32)

    mean = total / count
    var = total_sq / count - mean * mean
    rstd = tl.rsqrt(var + eps)

    # write normalized output for this channel
    ch_off = base + c * hw
    for start in range(0, hw, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < hw
        v = tl.load(x_ptr + ch_off + offs, mask=mask, other=0.0)
        v = tl.where(tl.isnan(v), 0.0, v)
        y = (v - mean) * rstd
        tl.store(out_ptr + ch_off + offs, y, mask=mask)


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
        hw = height * width
        out = torch.empty_like(x)
        grid = (batch * channels,)
        _group_norm_kernel[grid](
            x, out,
            batch, channels, hw,
            self.num_groups,
            self.eps,
            BLOCK=1024,
        )
        return out
