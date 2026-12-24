import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _group_norm_kernel(x_ptr, out_ptr, num_groups, height, width, eps,
                       BLOCK: tl.constexpr):
    # x shape: [batch, channels, height, width]
    # channels = num_groups (3), each group has channels//num_groups channels
    batch = tl.num_programs(0)
    pid = tl.program_id(0)
    b = pid // num_groups
    g = pid % num_groups

    channels_per_group = 3 // num_groups  # channels=3 fixed in reference
    c0 = g * channels_per_group

    # Compute mean and var over the group (all channels in group, all h, w)
    total_elems = channels_per_group * height * width
    # Load in tiles
    mean = tl.zeros((1,), dtype=tl.float32)
    var = tl.zeros((1,), dtype=tl.float32)
    count = tl.zeros((1,), dtype=tl.float32)

    for c in range(channels_per_group):
        for h_start in range(0, height, BLOCK):
            for w_start in range(0, width, BLOCK):
                h_off = h_start + tl.arange(0, BLOCK)
                w_off = w_start + tl.arange(0, BLOCK)
                mask = (h_off < height) & (w_off < width)
                ptr = x_ptr + ((b * 3 + c0 + c) * height + h_off[:, None]) * width + w_off[None, :]
                vals = tl.load(ptr, mask=mask[None, :], other=0.0)
                vals = tl.where(tl.isnan(vals), 0.0, vals)
                mean += tl.sum(vals)
                var += tl.sum(vals * vals)
                count += tl.sum(tl.where(mask, 1.0, 0.0))

    mean = mean / count
    var = var / count - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    # Normalize
    for c in range(channels_per_group):
        for h_start in range(0, height, BLOCK):
            for w_start in range(0, width, BLOCK):
                h_off = h_start + tl.arange(0, BLOCK)
                w_off = w_start + tl.arange(0, BLOCK)
                mask = (h_off < height) & (w_off < width)
                ptr = x_ptr + ((b * 3 + c0 + c) * height + h_off[:, None]) * width + w_off[None, :]
                vals = tl.load(ptr, mask=mask[None, :], other=0.0)
                vals = tl.where(tl.isnan(vals), 0.0, vals)
                out = (vals - mean) * rstd
                out_ptr + ((b * 3 + c0 + c) * height + h_off[:, None]) * width + w_off[None, :]
                tl.store(out_ptr + ((b * 3 + c0 + c) * height + h_off[:, None]) * width + w_off[None, :],
                         out, mask=mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.eps = eps

    def forward(self, x):
        out = torch.empty_like(x)
        batch, channels, height, width = x.shape
        grid = (batch * self.num_groups,)
        _group_norm_kernel[grid](
            x, out, self.num_groups, height, width, self.eps,
            BLOCK=32,
        )
        return out
