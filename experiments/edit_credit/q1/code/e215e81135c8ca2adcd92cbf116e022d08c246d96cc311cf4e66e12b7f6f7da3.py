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
    # register and recover each rank using only tl.max / tl.sum (no argmax and
    # no -inf sentinel, both of which are version-fragile on the NPU backend):
    #   let T = the (r-1)-th largest value (T=+inf for r=0).  The r-th largest
    #   value is  m_r = max_c min(vals_c, T).  A channel c "owns" rank r-1 iff
    #   the number of channels strictly greater than vals_c equals r-1 and
    #   vals_c == m_r; hardswish(m_r) is then stored.
    pid = tl.program_id(0)
    HW = H * W
    n = pid // HW
    hw = pid % HW
    base = n * (C * HW) + hw

    offs_c = tl.arange(0, CBLK)
    mask_c = offs_c < C
    vals = tl.load(x_ptr + base + offs_c * HW, mask=mask_c, other=0.0)

    T = float('inf')  # threshold: the (r-1)-th largest value, +inf for r=0
    for r in tl.static_range(K):
        cnt = tl.sum(tl.where(vals > T, 1, 0), axis=0)
        sel = (cnt == r) & mask_c
        m = tl.max(tl.where(sel, vals, 0.0), axis=0)
        hm = m * tl.maximum(0.0, m + 3.0) / 6.0
        out_off = n * (K * HW) + r * HW + hw
        tl.store(out_ptr + out_off, hm)
        T = m  # next rank's threshold is the current r-th largest value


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
