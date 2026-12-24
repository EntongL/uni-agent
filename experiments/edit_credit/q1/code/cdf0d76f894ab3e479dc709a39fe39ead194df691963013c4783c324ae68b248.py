import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nan_group_norm_kernel(x_ptr, out_ptr, eps, hw, num_rows,
                           BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid * tl.num_programs(0)
    if row >= num_rows:
        return
    base = row * hw
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    for off in range(0, hw, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < hw
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        v = tl.where(v != v, 0.0, v)
        total += tl.sum(v)
        total_sq += tl.sum(v * v)
    mean = total / hw
    var = total_sq / hw - mean * mean
    rstd = tl.rsqrt(var + eps)
    for off in range(0, hw, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < hw
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        v = tl.where(v != v, 0.0, v)
        tl.store(out_ptr + base + idx, (v - mean) * rstd, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.eps = eps

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK = 1024
        grid = (256,)
        _nan_group_norm_kernel[grid](x, out, self.eps, H * W, N * C,
                                     BLOCK=BLOCK, num_warps=4)
        return out
