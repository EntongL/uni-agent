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
    x = tl.where(tl.isnan(x), 0.0, x)
    tl.store(Out + offs, x, mask=mask)


@triton.jit
def _group_norm_kernel(X, Out, C, H, num_groups, eps, BLOCK: tl.constexpr):
    # Each program handles one (batch, channel) plane.
    pid = tl.program_id(0)
    n = C * H
    b = pid // C
    c = pid % C
    group = c // (C // num_groups)
    plane_elems = H
    # Compute mean/var over the whole group: sum over all channels in group
    # and all spatial positions.
    group_channels = C // num_groups
    base = b * C * H
    mean = tl.zeros((), dtype=tl.float32)
    var = tl.zeros((), dtype=tl.float32)
    count = 0
    for gc in range(group_channels):
        ch = group * group_channels + gc
        for start in range(0, plane_elems, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < plane_elems
            x = tl.load(X + base + ch * H + offs, mask=mask, other=0.0)
            mean += tl.sum(x)
            var += tl.sum(x * x)
            count += tl.sum(mask.to(tl.float32))
    mean = mean / count
    var = var / count - mean * mean
    rstd = tl.math.rsqrt(var + eps)
    # Write normalized output for this channel
    for start in range(0, plane_elems, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < plane_elems
        x = tl.load(X + base + c * H + offs, mask=mask, other=0.0)
        y = (x - mean) * rstd
        tl.store(Out + base + c * H + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.channels = channels
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        nan_free = torch.empty_like(x)
        N = x.numel()
        BLOCK_CLEAN = 1024
        grid_clean = (triton.cdiv(N, BLOCK_CLEAN),)
        _nan_to_zero_kernel[grid_clean](x, nan_free, N, BLOCK=BLOCK_CLEAN)
        out = torch.empty_like(x)
        C = x.shape[1]
        H = x.shape[2] * x.shape[3]
        grid_gn = (x.shape[0] * C,)
        _group_norm_kernel[grid_gn](nan_free, out, C, H, self.num_groups, self.eps, BLOCK=1024)
        return out
