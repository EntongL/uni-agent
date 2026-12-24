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
    # register and iteratively peel off the current maximum (like topk) using
    # only tl.max / tl.argmax / tl.where.  Padded lanes (c >= C) are filled with
    # a large finite sentinel S so that (a) they never win the max and (b) they
    # never get removed (they are never == max), which keeps the per-channel
    # mask consistent.  The start threshold T is a large negative finite value
    # so the very first removal matches a real channel, not a padded lane.
    S = 1e30
    T = -1e30
    pid = tl.program_id(0)
    HW = H * W
    n = pid // HW
    hw = pid % HW
    base = n * (C * HW) + hw

    offs_c = tl.arange(0, CBLK)
    mask_c = offs_c < C
    vals = tl.load(x_ptr + base + offs_c * HW, mask=mask_c, other=S)

    for r in tl.static_range(K):
        m = tl.max(vals, axis=0)
        hm = m * tl.maximum(0.0, m + 3.0) / 6.0
        out_off = n * (K * HW) + r * HW + hw
        tl.store(out_ptr + out_off, hm)
        # remove one channel equal to the current max (first real occurrence)
        eq = (vals == m) & (vals < T)
        idx_eq = tl.argmax(eq.to(tl.int32), axis=0)
        vals = tl.where(offs_c == idx_eq, S, vals)
        T = m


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
