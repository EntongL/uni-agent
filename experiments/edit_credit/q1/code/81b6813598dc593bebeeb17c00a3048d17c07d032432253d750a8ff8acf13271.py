import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_kernel(X, Out, N, C, HW, num_groups, eps,
               BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    n = tl.program_id(0)
    c = tl.arange(0, BLOCK_C)
    mask_c = c < C
    g = c // (C // num_groups)
    base = X + n * C * HW
    # pass 1: accumulate per-group sum and sum-of-squares
    gsum = tl.zeros([num_groups], dtype=tl.float32)
    gsum2 = tl.zeros([num_groups], dtype=tl.float32)
    for h0 in range(0, HW, BLOCK_HW):
        hw = h0 + tl.arange(0, BLOCK_HW)
        mask_hw = hw < HW
        mask = mask_c[:, None] & mask_hw[None, :]
        x = tl.load(base + c[:, None] * HW + hw[None, :], mask=mask, other=0.0)
        x = tl.where(x != x, 0.0, x)
        for gg in range(0, num_groups):
            sel = (g == gg) & mask_c
            gsum += tl.sum(tl.where(sel[:, None], x, 0.0), axis=0)
            gsum2 += tl.sum(tl.where(sel[:, None], x * x, 0.0), axis=0)
    # per-group mean and var
    cnt = (C // num_groups) * HW
    mean = tl.zeros([BLOCK_C], dtype=tl.float32)
    var = tl.zeros([BLOCK_C], dtype=tl.float32)
    for gg in range(0, num_groups):
        m = gsum[gg] / cnt
        v = gsum2[gg] / cnt - m * m
        mean += tl.where(g == gg, m, 0.0)
        var += tl.where(g == gg, v, 0.0)
    # pass 2: normalize and store
    obase = Out + n * C * HW
    for h0 in range(0, HW, BLOCK_HW):
        hw = h0 + tl.arange(0, BLOCK_HW)
        mask_hw = hw < HW
        mask = mask_c[:, None] & mask_hw[None, :]
        x = tl.load(base + c[:, None] * HW + hw[None, :], mask=mask, other=0.0)
        x = tl.where(x != x, 0.0, x)
        y = (x - mean[:, None]) / tl.sqrt(var[:, None] + eps)
        tl.store(obase + c[:, None] * HW + hw[None, :], y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, num_groups, num_channels, eps):
        super().__init__()
        self.num_groups = num_groups
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        BLOCK_C = max(16, triton.next_power_of_2(C))
        BLOCK_HW = 128
        _gn_kernel[(N,)](
            x, out, N, C, HW, self.num_groups, self.eps,
            BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW,
        )
        return out
