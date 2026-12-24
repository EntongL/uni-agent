import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_group_norm_kernel(
    x_ptr,
    out_ptr,
    C, H, W,
    num_groups,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    N = x_ptr.shape[0]
    CPG = C // num_groups  # channels per group

    # base offset for this (n, group)
    base = pid * (CPG * H * W)
    total = CPG * H * W

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    # ---- pass 1: log1p, mean, var ----
    s1 = tl.zeros((), dtype=tl.float32)
    s2 = tl.zeros((), dtype=tl.float32)
    for start in range(0, total, BLOCK_SIZE):
        idx = start + offs
        m = idx < total
        v = tl.load(x_ptr + base + idx, mask=m, other=0.0).to(tl.float32)
        y = tl.log1p(v)
        s1 += tl.sum(y)
        s2 += tl.sum(y * y)

    mean = s1 / total
    var = s2 / total - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # ---- pass 2: normalize and store ----
    for start in range(0, total, BLOCK_SIZE):
        idx = start + offs
        m = idx < total
        v = tl.load(x_ptr + base + idx, mask=m, other=0.0).to(tl.float32)
        y = tl.log1p(v)
        yn = (y - mean) * rstd
        tl.store(out_ptr + base + idx, yn, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        total = (C // self.num_groups) * H * W
        BLOCK_SIZE = 1024
        grid = (N * self.num_groups,)
        _log1p_group_norm_kernel[grid](
            x, out, C, H, W,
            self.num_groups, self.eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
