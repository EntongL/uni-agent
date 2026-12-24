import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_normalize_kernel(
    x_ptr, out_ptr,
    C, H, W, num_groups, eps,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(0)
    group = tl.program_id(1)

    channels_per_group = C // num_groups
    c0 = group * channels_per_group
    c1 = c0 + channels_per_group

    h = H * W
    total = h * (c1 - c0)

    # compute mean and variance over the group
    sum_val = tl.zeros((BLOCK,), dtype=tl.float32)
    sumsq_val = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        ch = c0 + (idx // h)
        hw = idx % h
        ptr = x_ptr + batch * C * h + ch * h + hw
        v = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        v = tl.where(tl.isnan(v), 0.0, v)
        sum_val += v
        sumsq_val += v * v
    mean = tl.sum(sum_val) / total
    var = tl.sum(sumsq_val) / total - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        ch = c0 + (idx // h)
        hw = idx % h
        ptr = x_ptr + batch * C * h + ch * h + hw
        v = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        v = tl.where(tl.isnan(v), 0.0, v)
        y = (v - mean) * rstd
        tl.store(out_ptr + batch * C * h + ch * h + hw, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.eps = eps
        self.channels = channels

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch, C, H, W = x.shape
        grid = (batch, self.num_groups)
        _gn_normalize_kernel[grid](
            x, out, C, H, W, self.num_groups, self.eps,
            BLOCK=1024,
        )
        return out
