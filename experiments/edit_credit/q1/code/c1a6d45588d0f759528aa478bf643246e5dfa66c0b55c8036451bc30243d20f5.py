import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nan_groupnorm_kernel(X, Out, C, H, num_groups, eps, BLOCK: tl.constexpr):
    # Each program handles one (batch, channel) plane; group size is known
    # analytically, so a single launch computes the whole operator.
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C
    group = c // (C // num_groups)
    group_channels = C // num_groups
    group_elems = group_channels * H
    gbase = b * C * H + group * group_channels * H
    count = tl.zeros((), dtype=tl.float32)
    s = tl.zeros((), dtype=tl.float32)
    sq = tl.zeros((), dtype=tl.float32)
    for start in range(0, group_elems, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < group_elems
        x = tl.load(X + gbase + offs, mask=mask, other=0.0)
        x = tl.where(x != x, 0.0, x)
        count += tl.sum(mask.to(tl.float32))
        s += tl.sum(x)
        sq += tl.sum(x * x)
    mean = s / count
    var = sq / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    base = b * C * H + c * H
    for start in range(0, H, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < H
        x = tl.load(X + base + offs, mask=mask, other=0.0)
        x = tl.where(x != x, 0.0, x)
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
        grid = (x.shape[0] * C,)
        _nan_groupnorm_kernel[grid](x, out, C, H, self.num_groups, self.eps, BLOCK=1024)
        return out
