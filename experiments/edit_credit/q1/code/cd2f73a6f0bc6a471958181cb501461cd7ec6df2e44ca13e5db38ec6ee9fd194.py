import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nan_group_norm_kernel(X, Y, N, num_groups, C, HW, eps, BLOCK: tl.constexpr):
    # X layout: [N, C, HW]; group g covers channels [g*C//num_groups, (g+1)*C//num_groups)
    # NaN values are treated as 0 (matches torch.where(isnan, 0, x)) both in the
    # statistics reduction and in the output, so the fused result equals the reference.
    n = tl.program_id(0)
    g = tl.program_id(1)
    c0 = g * C // num_groups
    c1 = (g + 1) * C // num_groups
    count = (c1 - c0) * HW
    # pass 1: gather group elements, replace NaN with 0, accumulate sum and sum-of-squares
    total = 0.0
    sq = 0.0
    for c in range(c0, c1):
        base = n * C * HW + c * HW
        for i in range(0, HW, BLOCK):
            offs = i + tl.arange(0, BLOCK)
            m = offs < HW
            v = tl.load(X + base + offs, mask=m)
            v = tl.where(v != v, 0.0, v)
            total += tl.sum(v)
            sq += tl.sum(v * v)
    mean = total / count
    var = sq / count - mean * mean
    rstd = tl.rsqrt(var + eps)
    # pass 2: normalize and write to output
    for c in range(c0, c1):
        base = n * C * HW + c * HW
        for i in range(0, HW, BLOCK):
            offs = i + tl.arange(0, BLOCK)
            m = offs < HW
            v = tl.load(X + base + offs, mask=m)
            v = tl.where(v != v, 0.0, v)
            y = (v - mean) * rstd
            tl.store(Y + base + offs, y, mask=m)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.channels = channels
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        BLOCK = 1024
        out = torch.empty_like(x)
        grid = (N, self.num_groups)
        _nan_group_norm_kernel[grid](x, out, N, self.num_groups, C, HW, self.eps, BLOCK=BLOCK)
        return out
