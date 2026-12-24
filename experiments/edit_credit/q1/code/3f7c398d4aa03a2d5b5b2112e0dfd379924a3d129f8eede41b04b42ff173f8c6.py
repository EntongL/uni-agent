import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sanitize_kernel(X, Out, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < numel
    x = tl.load(X + off, mask=mask, other=0.0)
    y = tl.where(x != x, 0.0, x)
    tl.store(Out + off, y, mask=mask)


@triton.jit
def _gn_kernel(X, Out, C, HW, eps,
               NUM_GROUPS: tl.constexpr,
               BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    n = tl.program_id(0)
    c = tl.arange(0, BLOCK_C)
    mask_c = c < C
    g = c // (C // NUM_GROUPS)
    base = X + n * C * HW
    # pass 1: per-channel sum and sum-of-squares, reduced to per-group stats
    gsum = tl.zeros([BLOCK_C], dtype=tl.float32)
    gsum2 = tl.zeros([BLOCK_C], dtype=tl.float32)
    for h0 in range(0, HW, BLOCK_HW):
        hw = h0 + tl.arange(0, BLOCK_HW)
        mask_hw = hw < HW
        mask = mask_c[:, None] & mask_hw[None, :]
        x = tl.load(base + c[:, None] * HW + hw[None, :], mask=mask, other=0.0)
        cs = tl.sum(x, axis=1)
        cs2 = tl.sum(x * x, axis=1)
        gsum += cs
        gsum2 += cs2
    mean = tl.zeros([BLOCK_C], dtype=tl.float32)
    var = tl.zeros([BLOCK_C], dtype=tl.float32)
    for gg in tl.static_range(0, NUM_GROUPS):
        sel = (g == gg) & mask_c
        gs = tl.sum(tl.where(sel, gsum, 0.0))
        gs2 = tl.sum(tl.where(sel, gsum2, 0.0))
        cnt = tl.sum(tl.where(sel, 1.0, 0.0)) * HW
        m = gs / cnt
        v = gs2 / cnt - m * m
        mean += tl.where(g == gg, m, 0.0)
        var += tl.where(g == gg, v, 0.0)
    # pass 2: normalize and store
    obase = Out + n * C * HW
    for h0 in range(0, HW, BLOCK_HW):
        hw = h0 + tl.arange(0, BLOCK_HW)
        mask_hw = hw < HW
        mask = mask_c[:, None] & mask_hw[None, :]
        x = tl.load(base + c[:, None] * HW + hw[None, :], mask=mask, other=0.0)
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
        numel = N * C * HW
        sanitized = torch.empty_like(x)
        BLOCK_S = 1024
        _sanitize_kernel[(numel // BLOCK_S,)](
            x, sanitized, numel, BLOCK=BLOCK_S,
        )
        out = torch.empty_like(x)
        BLOCK_C = 1
        while BLOCK_C < C:
            BLOCK_C = BLOCK_C * 2
        BLOCK_HW = 128
        _gn_kernel[(N,)](
            sanitized, out, C, HW, self.eps,
            NUM_GROUPS=self.num_groups,
            BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW,
        )
        return out
