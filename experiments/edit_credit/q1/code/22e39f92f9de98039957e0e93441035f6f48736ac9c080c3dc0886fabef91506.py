import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _group_norm_kernel(
    x_ptr, out_ptr,
    channels, height, width, num_groups, eps,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, group) reduction over the group's pixels.
    # group size in elements = (channels // num_groups) * height * width
    batch = tl.program_id(0)
    group = tl.program_id(1)

    c_per_group = channels // num_groups
    base = batch * channels * height * width
    group_elems = c_per_group * height * width

    # First pass: compute sum and sum of squares over the group
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    for off in range(0, group_elems, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < group_elems
        c = group * c_per_group + idx // (height * width)
        hw = idx % (height * width)
        addr = base + c * height * width + hw
        v = tl.load(x_ptr + addr, mask=mask, other=0.0)
        v = tl.where(tl.isnan(v), 0.0, v)
        total += tl.sum(v)
        total_sq += tl.sum(v * v)

    mean = total / group_elems
    var = total_sq / group_elems - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    # Second pass: normalize and store
    for off in range(0, group_elems, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < group_elems
        c = group * c_per_group + idx // (height * width)
        hw = idx % (height * width)
        addr = base + c * height * width + hw
        v = tl.load(x_ptr + addr, mask=mask, other=0.0)
        v = tl.where(tl.isnan(v), 0.0, v)
        y = (v - mean) * rstd
        tl.store(out_ptr + addr, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.channels = channels
        self.num_groups = num_groups
        self.eps = eps

    def forward(self, x):
        out = torch.empty_like(x)
        batch = x.shape[0]
        grid = (batch, self.num_groups)
        _group_norm_kernel[grid](
            x, out,
            self.channels, x.shape[2], x.shape[3], self.num_groups, self.eps,
            BLOCK=1024,
        )
        return out
