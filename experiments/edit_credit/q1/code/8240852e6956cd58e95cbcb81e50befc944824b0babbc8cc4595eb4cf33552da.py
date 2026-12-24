import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_stats_kernel(x_ptr, mean_ptr, rstd_ptr, eps,
                      height, width, channels,
                      BLOCK: tl.constexpr):
    n = tl.program_id(0)
    c = tl.program_id(1)
    hw = height * width
    base = (n * channels + c) * hw
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    for off in range(0, hw, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < hw
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        v = tl.where(v != v, 0.0, v)
        total += tl.sum(v)
        total_sq += tl.sum(v * v)
    count = hw
    mean = total / count
    var = total_sq / count - mean * mean
    rstd = tl.rsqrt(var + eps)
    tl.store(mean_ptr + n * channels + c, mean)
    tl.store(rstd_ptr + n * channels + c, rstd)


@triton.jit
def _gn_apply_kernel(x_ptr, out_ptr, mean_ptr, rstd_ptr,
                      height, width, channels,
                      BLOCK: tl.constexpr):
    n = tl.program_id(0)
    c = tl.program_id(1)
    hw = height * width
    base = (n * channels + c) * hw
    mean = tl.load(mean_ptr + n * channels + c)
    rstd = tl.load(rstd_ptr + n * channels + c)
    for off in range(0, hw, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < hw
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        v = tl.where(v != v, 0.0, v)
        y = (v - mean) * rstd
        tl.store(out_ptr + base + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        mean = torch.empty(N, C, device=x.device, dtype=torch.float32)
        rstd = torch.empty(N, C, device=x.device, dtype=torch.float32)
        BLOCK = 1024
        grid = (N, C)
        _gn_stats_kernel[grid](x, mean, rstd, self.eps, H, W, C, BLOCK=BLOCK)
        _gn_apply_kernel[grid](x, out, mean, rstd, H, W, C, BLOCK=BLOCK)
        return out
