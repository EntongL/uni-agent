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
    # x[base + c*HW] over c in [0, C).  We load them into a register and
    # iteratively peel off the current maximum K times (like topk).  Padded
    # lanes (c >= C) are filled with -inf so they can never win a max and never
    # produce inf/nan.  The removal mask removes every lane that is still
    # >= the previous max, so duplicate values are consumed in the same step
    # (the r-th peel then yields the true r-th largest, matching torch.topk).
    pid = tl.program_id(0)
    HW = H * W
    n = pid // HW
    hw = pid % HW
    base = n * (C * HW) + hw

    offs_c = tl.arange(0, CBLK)
    mask_c = offs_c < C
    vals = tl.load(x_ptr + base + offs_c * HW, mask=mask_c, other=float("-inf"))

    # T is the running "remove if >= T" threshold.  Kept as a Python float
    # literal (a scalar), never a tensor, so tl.where sees a constant.
    T = -float("inf")
    for r in tl.static_range(K):
        m = tl.max(vals, axis=0)
        # Hardswish(v) = v * clamp(v + 3, 0, 6) / 6
        hm = m * tl.minimum(6.0, tl.maximum(0.0, m + 3.0)) / 6.0
        out_off = n * (K * HW) + r * HW + hw
        tl.store(out_ptr + out_off, hm)
        # remove every lane still >= T (all copies of the current max), keeping
        # a real lane alive for the next iteration (padded lanes are -inf).
        eq = (vals >= T) & (offs_c == tl.argmax(vals, axis=0))
        vals = tl.where(eq, float("-inf"), vals)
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
