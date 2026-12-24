import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_remainder_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                                 batch_size, num_channels, hw, num_groups,
                                 eps, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one (batch, group) pair
    b = pid // num_groups
    g = pid % num_groups

    channels_per_group = num_channels // num_groups
    ch_start = g * channels_per_group
    ch_end = ch_start + channels_per_group

    # compute mean and variance over the group
    # group size = channels_per_group * hw
    total_elems = channels_per_group * hw

    # First pass: compute sum and sum of squares
    _sum = tl.zeros((), dtype=tl.float32)
    _sum_sq = tl.zeros((), dtype=tl.float32)

    for ch in range(ch_start, ch_end):
        for off in tl.range(0, hw, BLOCK):
            indices = off + tl.arange(0, BLOCK)
            mask = indices < hw
            vals = tl.load(x_ptr + (b * num_channels + ch) * hw + indices, mask=mask, other=0.0)
            _sum += tl.sum(vals)
            _sum_sq += tl.sum(vals * vals)

    mean = _sum / total_elems
    var = _sum_sq / total_elems - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # Second pass: normalize and apply remainder
    for ch in range(ch_start, ch_end):
        w = tl.load(weight_ptr + ch)
        b_bias = tl.load(bias_ptr + ch)
        for off in tl.range(0, hw, BLOCK):
            indices = off + tl.arange(0, BLOCK)
            mask = indices < hw
            vals = tl.load(x_ptr + (b * num_channels + ch) * hw + indices, mask=mask, other=0.0)
            normalized = (vals - mean) * rstd * w + b_bias
            # torch.remainder(x, 2.0) = x - 2.0 * floor(x / 2.0)
            result = normalized - 2.0 * tl.floor(normalized / 2.0)
            tl.store(out_ptr + (b * num_channels + ch) * hw + indices, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        x = x.contiguous()
        batch_size, num_channels, height, width = x.shape
        hw = height * width
        out = torch.empty_like(x)
        grid = (batch_size * self.num_groups,)
        _groupnorm_remainder_kernel[grid](
            x, self.weight, self.bias, out,
            batch_size, num_channels, hw, self.num_groups,
            1e-5,
            BLOCK=128,
        )
        return out
