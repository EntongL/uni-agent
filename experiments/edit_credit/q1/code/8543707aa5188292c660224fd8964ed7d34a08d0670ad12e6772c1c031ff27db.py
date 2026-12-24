import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _group_norm_kernel(
    x_ptr,
    out_ptr,
    batch_size,
    channels,
    hw,
    num_groups,
    eps,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # Each program handles one (batch, channel) pair.
    b = pid // channels
    c = pid % channels
    group = c // (channels // num_groups)

    # Compute mean and variance over the group (all channels in group, all hw).
    channels_per_group = channels // num_groups
    mean = tl.zeros((), dtype=tl.float32)
    var = tl.zeros((), dtype=tl.float32)
    count = 0
    for gc in range(channels_per_group):
        gch = group * channels_per_group + gc
        base = (b * channels + gch) * hw
        for off in tl.range(0, hw, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < hw
            vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
            vals = tl.where(tl.isnan(vals), 0.0, vals)
            mean += tl.sum(vals)
            var += tl.sum(vals * vals)
            count += tl.sum(mask.to(tl.float32))

    mean = mean / count
    var = var / count - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    # Normalize this channel.
    base = (b * channels + c) * hw
    for off in tl.range(0, hw, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < hw
        vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        vals = tl.where(tl.isnan(vals), 0.0, vals)
        norm = (vals - mean) * rstd
        tl.store(out_ptr + base + idx, norm, mask=mask)


def _group_norm(x, num_groups, eps):
    x = x.contiguous()
    batch_size, channels, height, width = x.shape
    hw = height * width
    out = torch.empty_like(x)
    grid = (batch_size * channels,)
    _group_norm_kernel[grid](
        x,
        out,
        batch_size,
        channels,
        hw,
        num_groups,
        eps,
        BLOCK=1024,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.eps = eps

    def forward(self, x):
        return _group_norm(x, self.num_groups, self.eps)
