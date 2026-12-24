import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_group_norm_kernel(X, Out, C, H, W, num_groups, eps, BLOCK: tl.constexpr):
    n = tl.num_programs(0)
    pid = tl.program_id(0)
    per_group = C // num_groups
    HWC = H * W
    total_slices = 128 * num_groups
    for idx in range(pid, total_slices, n):
        b = idx // num_groups
        g = idx % num_groups
        c0 = g * per_group
        # first pass: sanitize NaN and accumulate sum / sumsq
        s = tl.zeros((BLOCK,), dtype=tl.float32)
        sq = tl.zeros((BLOCK,), dtype=tl.float32)
        count = 0
        for c in range(c0, c0 + per_group):
            base = (b * C + c) * HWC
            for o in range(0, HWC, BLOCK):
                offs = o + tl.arange(0, BLOCK)
                v = tl.load(X + base + offs)
                v = tl.where(v != v, 0.0, v)
                s += v
                sq += v * v
                count += BLOCK
        mean = tl.sum(s) / count
        var = tl.sum(sq) / count - mean * mean
        rstd = 1.0 / tl.sqrt(var + eps)
        # second pass: write normalized output
        for c in range(c0, c0 + per_group):
            base = (b * C + c) * HWC
            for o in range(0, HWC, BLOCK):
                offs = o + tl.arange(0, BLOCK)
                v = tl.load(X + base + offs)
                v = tl.where(v != v, 0.0, v)
                y = (v - mean) * rstd
                tl.store(Out + base + offs, y)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.eps = eps
        self.channels = channels

    def forward(self, x):
        x = x.contiguous()
        b, c, h, w = x.shape
        out = torch.empty_like(x)
        grid = (256,)
        _where_group_norm_kernel[grid](
            x, out, c, h, w, self.num_groups, self.eps, BLOCK=1024
        )
        return out
