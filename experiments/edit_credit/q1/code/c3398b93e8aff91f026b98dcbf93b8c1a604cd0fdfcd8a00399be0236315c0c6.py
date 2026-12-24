import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _group_norm_remainder_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    num_h, num_w, num_groups, num_channels,
    TILE: tl.constexpr,
):
    # each program handles one (batch, group)
    b = tl.program_id(0)
    g = tl.program_id(1)

    # channel range for this group
    # channels per group = num_channels // num_groups
    cpg = num_channels // num_groups
    c_start = g * cpg

    # compute mean and variance over the group: sum over channels in group and all h,w
    # total elements in group = cpg * num_h * num_w
    total = cpg * num_h * num_w

    # accumulate sum and sumsq
    _sum = tl.zeros((), dtype=tl.float32)
    _sumsq = tl.zeros((), dtype=tl.float32)

    # iterate over channels in group, and over h*w in tiles
    for c in range(c_start, c_start + cpg):
        for hw_off in range(0, num_h * num_w, TILE):
            hw_idx = hw_off + tl.arange(0, TILE)
            mask = hw_idx < num_h * num_w
            # x layout: (batch, channels, h, w) -> index = b*num_channels*num_h*num_w + c*num_h*num_w + hw
            base = b * num_channels * num_h * num_w + c * num_h * num_w
            vals = tl.load(x_ptr + base + hw_idx, mask=mask, other=0.0)
            _sum += tl.sum(vals)
            _sumsq += tl.sum(vals * vals)

    mean = _sum / total
    var = _sumsq / total - mean * mean
    rstd = 1.0 / tl.sqrt(var + 1e-5)

    # now compute normalized output and store
    for c in range(c_start, c_start + cpg):
        w_val = tl.load(weight_ptr + c)
        b_val = tl.load(bias_ptr + c)
        for hw_off in range(0, num_h * num_w, TILE):
            hw_idx = hw_off + tl.arange(0, TILE)
            mask = hw_idx < num_h * num_w
            base = b * num_channels * num_h * num_w + c * num_h * num_w
            vals = tl.load(x_ptr + base + hw_idx, mask=mask, other=0.0)
            normed = (vals - mean) * rstd * w_val + b_val
            # torch.remainder(normed, 2.0) = normed - 2.0 * floor(normed / 2.0)
            result = normed - 2.0 * tl.floor(normed / 2.0)
            tl.store(out_ptr + base + hw_idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=num_channels)
        self._num_channels = num_channels
        self._num_groups = num_groups

    def forward(self, x):
        out = torch.empty_like(x)
        batch_size = x.shape[0]
        num_h = x.shape[2]
        num_w = x.shape[3]
        grid = (batch_size, self._num_groups)
        _group_norm_remainder_kernel[grid](
            x, self.group_norm.weight, self.group_norm.bias, out,
            num_h, num_w, self._num_groups, self._num_channels,
            TILE=1024,
        )
        return out
