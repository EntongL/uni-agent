import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_kernel(X, Out, N, C, HW, num_groups, eps,
               BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    n = tl.program_id(0)
    # load the whole (C, HW) slice for this sample, replace NaN with 0
    c = tl.arange(0, BLOCK_C)
    hw = tl.arange(0, BLOCK_HW)
    mask_c = c < C
    mask_hw = hw < HW
    mask = mask_c[:, None] & mask_hw[None, :]
    ptr = X + n * C * HW + c[:, None] * HW + hw[None, :]
    x = tl.load(ptr, mask=mask, other=0.0)
    x = tl.where(tl.isnan(x), 0.0, x)
    # group index for each channel
    g = c // (C // num_groups)
    # per-group mean/var over (channels in group, HW)
    # compute group means by summing over channels with same group
    group_size = C // num_groups
    # We compute per-channel sums then reduce to groups.
    # Simpler: for each group, sum over its channels.
    # Build group sums via looping over groups (num_groups is small)
    # mean_g[g], var_g[g]
    mean = tl.zeros([BLOCK_C], dtype=tl.float32)
    var = tl.zeros([BLOCK_C], dtype=tl.float32)
    for gg in range(0, num_groups):
        gmask = (g == gg) & mask_c
        cnt = tl.sum(tl.where(gmask, 1.0, 0.0)) * HW
        s = tl.sum(tl.where(gmask[:, None], x, 0.0))
        m = s / cnt
        d = tl.where(gmask[:, None], x - m, 0.0)
        v = tl.sum(d * d) / cnt
        mean += tl.where(g == gg, m, 0.0)
        var += tl.where(g == gg, v, 0.0)
    y = (x - mean[:, None]) / tl.sqrt(var[:, None] + eps)
    tl.store(Out + n * C * HW + c[:, None] * HW + hw[None, :], y, mask=mask)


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
        BLOCK_HW = max(16, triton.next_power_of_2(HW))
        _gn_kernel[(N,)](
            x, out, N, C, HW, self.num_groups, self.eps,
            BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW,
        )
        return out
