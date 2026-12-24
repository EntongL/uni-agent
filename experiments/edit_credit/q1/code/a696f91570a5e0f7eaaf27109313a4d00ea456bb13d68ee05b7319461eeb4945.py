import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _group_norm_remainder_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    num_channels, num_groups, hw, eps,
    BLOCK_HW: tl.constexpr,
):
    # each program handles one (batch, group)
    pid = tl.program_id(0)
    num_groups_per_batch = num_groups
    batch = pid // num_groups
    group = pid % num_groups

    channels_per_group = num_channels // num_groups
    c_start = group * channels_per_group

    # compute mean and var over the group
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    for c in range(channels_per_group):
        channel = c_start + c
        base = batch * num_channels * hw + channel * hw
        acc = tl.zeros((), dtype=tl.float32)
        acc_sq = tl.zeros((), dtype=tl.float32)
        for off in range(0, hw, BLOCK_HW):
            idx = off + tl.arange(0, BLOCK_HW)
            mask = idx < hw
            vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
            acc += tl.sum(vals)
            acc_sq += tl.sum(vals * vals)
        total += acc
        total_sq += acc_sq

    count = channels_per_group * hw
    mean = total / count
    var = total_sq / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # normalize and store
    for c in range(channels_per_group):
        channel = c_start + c
        base = batch * num_channels * hw + channel * hw
        w = tl.load(weight_ptr + channel).to(tl.float32)
        b = tl.load(bias_ptr + channel).to(tl.float32)
        for off in range(0, hw, BLOCK_HW):
            idx = off + tl.arange(0, BLOCK_HW)
            mask = idx < hw
            vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
            normed = (vals - mean) * rstd * w + b
            result = tl.math.fmod(normed, 2.0)
            tl.store(out_ptr + base + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.eps = 1e-5
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        x = x.contiguous()
        batch_size, num_channels, height, width = x.shape
        hw = height * width
        out = torch.empty_like(x)
        grid = (batch_size * self.num_groups,)
        _group_norm_remainder_kernel[grid](
            x, self.weight, self.bias, out,
            num_channels, self.num_groups, hw, self.eps,
            BLOCK_HW=32,
        )
        return out
