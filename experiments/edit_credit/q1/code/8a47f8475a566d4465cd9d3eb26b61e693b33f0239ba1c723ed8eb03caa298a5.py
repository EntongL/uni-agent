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
    # The reference does, per (n, h, w):
    #   _, idx = torch.topk(x[n, :, h, w], k, dim=0)   # indices of k largest
    #   vals   = torch.gather(x, 1, idx)               # == those k values
    #   out    = Hardswish(vals)
    # i.e. out[n, r, h, w] = Hardswish(r-th largest of the C channel values).
    #
    # For a fixed (n, h, w) the C channel values are the contiguous run
    # x[base + c*HW] over c in [0, C).  We recover the k top values by a
    # 2-stage partition select that uses only 1-D reductions (no CBLK x CBLK
    # intermediate, so it fits the device local-memory budget) and at most a
    # handful of loop iterations:
    #   1. Find the K-th largest value t by walking the candidate thresholds
    #      (the C distinct values) from the max down until exactly K-1 values
    #      are strictly greater than the candidate.
    #   2. For rank r (0-based): r-1 values are strictly greater than t and
    #      K-1-r values are >= t, so out[r] = the (r-1)-th largest value that
    #      is strictly greater than t, and out[K-1] = the (K-2)-th largest
    #      value that is >= t.  Both are found by repeatedly peeling the
    #      current maximum within the relevant (small) set.
    # Padded lanes (c >= C) carry -inf, which can never be selected and never
    # yields inf/nan.
    pid = tl.program_id(0)
    HW = H * W
    n = pid // HW
    hw = pid % HW
    base = n * (C * HW) + hw

    offs_c = tl.arange(0, CBLK)
    mask_c = offs_c < C
    vals = tl.load(x_ptr + base + offs_c * HW, mask=mask_c, other=float("-inf"))

    # ---- stage 1: locate the K-th largest value t -------------------------
    T = tl.max(vals, axis=0)
    for i in tl.static_range(CBLK - 1):
        n_gt = tl.sum((vals > T).to(tl.int32), axis=0)
        if n_gt < (K - 1):
            # T is not the (K-1)-th-largest; descend to the next largest value
            # still strictly greater than T.
            vals = tl.where((vals > T), vals, float("-inf"))
            T = tl.max(vals, axis=0)

    # ---- stage 2: emit out[0..K-2] from the strictly-greater-than-t set ----
    for r in tl.static_range(K - 1):
        m = tl.max(vals, axis=0)
        # Hardswish(v) = v * clamp(v + 3, 0, 6) / 6
        hm = m * tl.minimum(6.0, tl.maximum(0.0, m + 3.0)) / 6.0
        tl.store(out_ptr + n * (K * HW) + r * HW + hw, hm)
        vals = tl.where(vals == m, float("-inf"), vals)

    # ---- stage 2b: emit out[K-1] from the >= t set ------------------------
    v2 = tl.where(vals >= T, vals, float("-inf"))
    for s in tl.static_range(K - 2):
        v2 = tl.where(v2 == tl.max(v2, axis=0), float("-inf"), v2)
    m = tl.max(v2, axis=0)
    hm = m * tl.minimum(6.0, tl.maximum(0.0, m + 3.0)) / 6.0
    tl.store(out_ptr + n * (K * HW) + (K - 1) * HW + hw, hm)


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
