import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _group_norm_kernel(
    x_ptr, out_ptr,
    num_channels, height, width,
    num_groups, eps,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # each program handles one (batch, channel) plane
    batch = pid // num_channels
    channel = pid % num_channels
    group = channel // (num_channels // num_groups)
    plane_size = height * width
    plane_off = batch * num_channels * plane_size + channel * plane_size

    # first pass: mean and variance over the group
    # group plane count
    channels_per_group = num_channels // num_groups
    group_start_channel = group * channels_per_group
    group_base = batch * num_channels * plane_size + group_start_channel * plane_size

    sum_val = tl.zeros((), dtype=tl.float32)
    sum_sq = tl.zeros((), dtype=tl.float32)
    for c in range(channels_per_group):
        for off in range(0, plane_size, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < plane_size
            vals = tl.load(x_ptr + group_base + c * plane_size + idx, mask=mask, other=0.0)
            vals = tl.where(tl.isnan(vals), 0.0, vals)
            sum_val += tl.sum(vals)
            sum_sq += tl.sum(vals * vals)

    group_size = channels_per_group * plane_size
    mean = sum_val / group_size
    var = sum_sq / group_size - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    # second pass: normalize
    for off in range(0, plane_size, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < plane_size
        vals = tl.load(x_ptr + plane_off + idx, mask=mask, other=0.0)
        vals = tl.where(tl.isnan(vals), 0.0, vals)
        out = (vals - mean) * rstd
        tl.store(out_ptr + plane_off + idx, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        batch, num_channels, height, width = x.shape
        out = torch.empty_like(x)
        grid = (batch * num_channels,)
        _group_norm_kernel[grid](
            x, out,
            num_channels, height, width,
            self.num_groups, self.eps,
            BLOCK=1024,
        )
        return out
