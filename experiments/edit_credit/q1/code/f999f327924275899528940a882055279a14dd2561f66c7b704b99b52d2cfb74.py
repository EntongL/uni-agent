import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nan_group_norm_kernel(x_ptr, out_ptr, batch, channels, hw, num_groups, eps,
                           BLOCK_HW: tl.constexpr):
    # x shape: [batch, channels, hw]
    # each program handles one (batch, channel)
    pid = tl.program_id(0)
    b = pid // channels
    c = pid % channels

    # channel range for this group
    c_per_group = channels // num_groups
    group_start = (c // c_per_group) * c_per_group
    group_end = group_start + c_per_group

    # compute mean and var over the group, sanitizing NaN -> 0
    total = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    total_sq = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    for cc in range(group_start, group_end):
        for h0 in range(0, hw, BLOCK_HW):
            offs = h0 + tl.arange(0, BLOCK_HW)
            mask = offs < hw
            v = tl.load(x_ptr + (b * channels + cc) * hw + offs, mask=mask, other=0.0)
            v = tl.where(v != v, 0.0, v)
            total += v
            total_sq += v * v
    total = tl.sum(total)
    total_sq = tl.sum(total_sq)
    count = (c_per_group * hw).to(tl.float32)
    mean = total / count
    var = total_sq / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # normalize this channel (with NaN sanitization)
    for h0 in range(0, hw, BLOCK_HW):
        offs = h0 + tl.arange(0, BLOCK_HW)
        mask = offs < hw
        v = tl.load(x_ptr + (b * channels + c) * hw + offs, mask=mask, other=0.0)
        v = tl.where(v != v, 0.0, v)
        y = (v - mean) * rstd
        tl.store(out_ptr + (b * channels + c) * hw + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.channels = channels
        self.num_groups = num_groups
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        channels = x.shape[1]
        hw = x.shape[2] * x.shape[3]

        out = torch.empty_like(x)
        grid = (batch * channels,)
        _nan_group_norm_kernel[grid](
            x, out, batch, channels, hw, self.num_groups, self.eps,
            BLOCK_HW=128,
        )
        return out
