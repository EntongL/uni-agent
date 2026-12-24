import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _channel_topk_gather_hardswish_kernel(
    x_ptr,
    out_ptr,
    N, C, H, W,
    K: tl.constexpr,
    CBLK: tl.constexpr,
):
    # One program per (n, h, w).  The reference computes, for every (n, h, w),
    # torch.topk(x, k, dim=1) -> indices of the k largest channel values, then
    # torch.gather(x, 1, indices) which recovers exactly those k values, then
    # Hardswish.  So per (n, h, w) we need the k largest values of the channel
    # vector x[n, :, h, w] (descending).
    #
    # C is the contiguous dimension, so the channel vector for a fixed (n, h, w)
    # is the contiguous run x[base + c*HW] over c in [0, C).  We load it into a
    # register and compute each rank r by counting, which is stable across
    # triton versions (no tl.argmax on scalars):
    #   rank_r = number of channels whose value is strictly greater than v_r,
    # where v_r is the r-th largest value.
    pid = tl.program_id(0)
    HW = H * W
    n = pid // HW
    hw = pid % HW
    base = n * (C * HW) + hw

    offs_c = tl.arange(0, CBLK)
    mask_c = offs_c < C
    vals = tl.load(x_ptr + base + offs_c * HW, mask=mask_c, other=float('-inf'))

    v = tl.max(vals, axis=0)  # v_r = r-th largest value, starts at the max
    for r in tl.static_range(K):
        # count of values strictly greater than v_r
        cnt = tl.sum(tl.where(vals > v, 1, 0), axis=0)
        # rank index of each channel among the k largest (C - cnt - 1)
        rk = C - cnt - 1
        sel = (rk == r) & mask_c
        m = tl.max(tl.where(sel, vals, float('-inf')), axis=0)
        hm = m * tl.maximum(0.0, m + 3.0) / 6.0
        out_off = n * (K * HW) + r * HW + hw
        tl.store(out_ptr + out_off, hm)
        # v_{r+1} = the largest value strictly below v_r (handles ties)
        v = tl.max(tl.where(vals < v, vals, float('-inf')), axis=0)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.num_channels = num_channels
        self.topk_k = topk_k

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.empty((N, self.topk_k, H, W), device=x.device, dtype=x.dtype)
        CBLK = triton.next_power_of_2(C)
        grid = (N * H * W,)
        _channel_topk_gather_hardswish_kernel[grid](
            x, out, N, C, H, W, self.topk_k, CBLK=CBLK
        )
        return out
