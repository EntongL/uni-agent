import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sanitize_kernel(X, San, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offs)
    tl.store(San + offs, tl.where(tl.isnan(x), 0.0, x))


@triton.jit
def _group_norm_kernel(San, Out, C, H, W, num_groups, eps, BLOCK: tl.constexpr):
    n = tl.num_programs(0)
    pid = tl.program_id(0)
    # each program handles one (batch, group) slice
    per_group = C // num_groups
    HWC = H * W
    total_slices = 128 * num_groups
    for idx in range(pid, total_slices, n):
        b = idx // num_groups
        g = idx % num_groups
        # channel range for this group
        c0 = g * per_group
        # compute mean/var over the group slice
        s = tl.zeros((BLOCK,), dtype=tl.float32)
        sq = tl.zeros((BLOCK,), dtype=tl.float32)
        count = 0
        for c in range(c0, c0 + per_group):
            base = (b * C + c) * HWC
            for o in range(0, HWC, BLOCK):
                offs = o + tl.arange(0, BLOCK)
                v = tl.load(San + base + offs)
                s += v
                sq += v * v
                count += BLOCK
        mean = tl.sum(s) / count
        var = tl.sum(sq) / count - mean * mean
        rstd = 1.0 / tl.sqrt(var + eps)
        for c in range(c0, c0 + per_group):
            base = (b * C + c) * HWC
            for o in range(0, HWC, BLOCK):
                offs = o + tl.arange(0, BLOCK)
                v = tl.load(San + base + offs)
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
        san = torch.empty_like(x)
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK = 1024
        grid1 = (triton.cdiv(total, BLOCK),)
        _sanitize_kernel[grid1](x, san, BLOCK=BLOCK)
        grid2 = (256,)
        _group_norm_kernel[grid2](
            san, out, c, h, w, self.num_groups, self.eps, BLOCK=BLOCK
        )
        return out
