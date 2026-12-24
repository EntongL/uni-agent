import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nan_to_zero_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.where(tl.isnan(x), 0.0, x)
    tl.store(Out + offs, y, mask=mask)


@triton.jit
def _group_norm_kernel(X, Out, C, H, W, NumGroups, Eps, BLOCK: tl.constexpr):
    # Grid over (batch, group). Each program handles one (n, g) group.
    n = tl.program_id(0)
    g = tl.program_id(1)
    c_per_group = C // NumGroups
    # group channel range
    c_start = g * c_per_group
    c_end = c_start + c_per_group

    # compute mean and variance over the group's channels and spatial dims
    base = n * C * H * W
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    for c in range(c_start, c_end):
        for h in range(0, H, BLOCK):
            offs = h + tl.arange(0, BLOCK)
            mask = offs < H
            ptr = base + (c * H * W) + offs * W
            # load a tile of width W (assume W fits in BLOCK)
            wmask = mask
            vals = tl.load(X + ptr, mask=wmask, other=0.0)
            total += tl.sum(vals)
            total_sq += tl.sum(vals * vals)

    numel = c_per_group * H * W
    mean = total / numel
    var = total_sq / numel - mean * mean
    rstd = tl.math.rsqrt(var + Eps)

    # normalize
    for c in range(c_start, c_end):
        for h in range(0, H, BLOCK):
            offs = h + tl.arange(0, BLOCK)
            mask = offs < H
            ptr = base + (c * H * W) + offs * W
            vals = tl.load(X + ptr, mask=mask, other=0.0)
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
        cleaned = torch.empty_like(x)
        N = x.numel()
        BLOCK = 1024
        grid1 = (triton.cdiv(N, BLOCK),)
        _nan_to_zero_kernel[grid1](x, cleaned, N, BLOCK=BLOCK)

        out = torch.empty_like(x)
        BLOCK2 = 32
        grid2 = (B, self.num_groups)
        _group_norm_kernel[grid2](
            cleaned, out, C, H, W, self.num_groups, self.eps, BLOCK=BLOCK2
        )
        return out
