import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_isnan_group_norm_kernel(X, Out, C, H, W: tl.constexpr, NumGroups, Eps, BLOCK: tl.constexpr):
    # Grid over (batch, group). Each program handles one (n, g) group.
    n = tl.program_id(0)
    g = tl.program_id(1)
    c_per_group = C // NumGroups
    c_start = g * c_per_group
    c_end = c_start + c_per_group

    base = n * C * H * W
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    for c in range(c_start, c_end):
        for h in range(0, H, BLOCK):
            offs_h = h + tl.arange(0, BLOCK)
            offs_w = tl.arange(0, W)
            mask = (offs_h < H)[:, None]
            ptr = base + (c * H * W) + offs_h[:, None] * W + offs_w[None, :]
            vals = tl.load(X + ptr, mask=mask, other=0.0)
            vals = tl.where(vals != vals, 0.0, vals)
            total += tl.sum(vals)
            total_sq += tl.sum(vals * vals)

    numel = c_per_group * H * W
    mean = total / numel
    var = total_sq / numel - mean * mean
    rstd = tl.math.rsqrt(var + Eps)

    for c in range(c_start, c_end):
        for h in range(0, H, BLOCK):
            offs_h = h + tl.arange(0, BLOCK)
            offs_w = tl.arange(0, W)
            mask = (offs_h < H)[:, None]
            ptr = base + (c * H * W) + offs_h[:, None] * W + offs_w[None, :]
            vals = tl.load(X + ptr, mask=mask, other=0.0)
            vals = tl.where(vals != vals, 0.0, vals)
            out = (vals - mean) * rstd
            tl.store(Out + ptr, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.channels = channels
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK = 32
        grid = (B, self.num_groups)
        _where_isnan_group_norm_kernel[grid](
            x, out, C, H, W=W, NumGroups=self.num_groups, Eps=self.eps, BLOCK=BLOCK
        )
        return out
