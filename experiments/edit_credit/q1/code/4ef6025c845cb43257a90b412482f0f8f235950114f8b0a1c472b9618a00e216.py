import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_group_norm_kernel(x, out,
                             batch_size, num_channels, height, width,
                             num_groups, eps,
                             channels_per_group, hw):
    batch = tl.program_id(0)
    group = tl.program_id(1)

    # channel range for this group
    c_start = group * channels_per_group
    c_end = c_start + channels_per_group

    # First pass: compute mean and variance over all elements in this (batch, group)
    base = x + batch * (num_channels * hw)
    total_sum = 0.0
    total_sq_sum = 0.0
    total_count = 0

    for c in range(c_start, c_end):
        row_base = base + c * hw
        for h_off in tl.range(0, hw, BLOCK_HW):
            offsets_h = h_off + tl.arange(0, BLOCK_HW)
            mask = offsets_h < hw
            vals = tl.load(row_base + offsets_h, mask=mask)
            y = tl.log1p(vals)
            total_sum += tl.sum(y)
            total_sq_sum += tl.sum(y * y)
            total_count += tl.sum(tl.where(mask, 1, 0))

    mean = total_sum / total_count
    var = total_sq_sum / total_count - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # Second pass: normalize and store
    for c in range(c_start, c_end):
        row_base_in = base + c * hw
        row_base_out = out + (batch * num_channels + c) * hw
        for h_off in tl.range(0, hw, BLOCK_HW):
            offsets_h = h_off + tl.arange(0, BLOCK_HW)
            mask = offsets_h < hw
            vals = tl.load(row_base_in + offsets_h, mask=mask)
            y = tl.log1p(vals)
            y_norm = (y - mean) * rstd
            tl.store(row_base_out + offsets_h, y_norm, mask=mask)


BLOCK_HW = 32


class ModelNew(nn.Module):
    def __init__(self, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps

    def forward(self, x):
        batch_size, num_channels, height, width = x.shape
        hw = height * width
        channels_per_group = num_channels // self.num_groups
        out = torch.empty_like(x)
        _log1p_group_norm_kernel[(batch_size, self.num_groups)](
            x, out,
            batch_size, num_channels, height, width,
            self.num_groups, self.eps,
            channels_per_group, hw,
            BLOCK_HW=BLOCK_HW,
        )
        return out
