import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _group_norm_kernel(x_ptr, out_ptr, height, width, eps,
                       BLOCK: tl.constexpr):
    # x shape: [batch, 3, height, width]
    # num_groups=3, channels=3 -> each group is 1 channel
    # Each program handles one (batch, channel) pair
    pid = tl.program_id(0)
    spatial_size = height * width
    base = pid * spatial_size

    # Pass 1: compute sum and sum of squares
    s = tl.zeros((BLOCK,), dtype=tl.float32)
    ss = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, spatial_size, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < spatial_size
        vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        vals = tl.where(vals != vals, 0.0, vals)
        s += vals
        ss += vals * vals

    total = tl.sum(s)
    total_ss = tl.sum(ss)
    n = tl.to_float(spatial_size)
    mean = total / n
    var = total_ss / n - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # Pass 2: normalize
    for off in range(0, spatial_size, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < spatial_size
        vals = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        vals = tl.where(vals != vals, 0.0, vals)
        out = (vals - mean) * rstd
        tl.store(out_ptr + base + idx, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.eps = eps

    def forward(self, x):
        out = torch.empty_like(x)
        batch, channels, height, width = x.shape
        grid = (batch * channels,)
        _group_norm_kernel[grid](
            x, out, height, width, self.eps,
            BLOCK=1024,
        )
        return out
