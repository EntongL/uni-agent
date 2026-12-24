import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nan_groupnorm_kernel(X, Out, C, H, num_groups, eps, BLOCK: tl.constexpr):
    # Each program handles one (batch, group) plane.
    pid = tl.program_id(0)
    B = tl.num_programs(0) // num_groups
    b = pid // num_groups
    g = pid % num_groups
    group_channels = C // num_groups
    base = b * C * H
    # Pass 1: zero out NaNs and accumulate group sum / sum-of-squares.
    count = tl.zeros((), dtype=tl.float32)
    s = tl.zeros((), dtype=tl.float32)
    sq = tl.zeros((), dtype=tl.float32)
    for start in range(0, group_channels * H, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < group_channels * H
        x = tl.load(X + base + offs, mask=mask, other=0.0)
        x = tl.where(x != x, 0.0, x)
        tl.store(Out + base + offs, x, mask=mask)
        count += tl.sum(mask.to(tl.float32))
        s += tl.sum(x)
        sq += tl.sum(x * x)
    mean = s / count
    var = sq / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    # Pass 2: normalize the group in place.
    for start in range(0, group_channels * H, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < group_channels * H
        x = tl.load(Out + base + offs, mask=mask, other=0.0)
        tl.store(Out + base + offs, (x - mean) * rstd, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.channels = channels
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        C = x.shape[1]
        H = x.shape[2] * x.shape[3]
        grid = (x.shape[0] * self.num_groups,)
        _nan_groupnorm_kernel[grid](x, out, C, H, self.num_groups, self.eps, BLOCK=1024)
        return out
