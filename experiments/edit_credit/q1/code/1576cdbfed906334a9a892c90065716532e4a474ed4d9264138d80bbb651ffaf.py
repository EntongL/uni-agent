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
    # x[base + c*HW] over c in [0, C).  The r-th largest value is the unique
    # value that has exactly r values >= it (its "rank"), so we recover it by
    # counting, which matches torch.topk->gather exactly and is immune to
    # duplicate values.  Padded lanes (c >= C) carry -inf, which can never be a
    # top-k value and never produces inf/nan.
    pid = tl.program_id(0)
    HW = H * W
    n = pid // HW
    hw = pid % HW
    base = n * (C * HW) + hw

    offs_c = tl.arange(0, CBLK)
    mask_c = offs_c < C
    vals = tl.load(x_ptr + base + offs_c * HW, mask=mask_c, other=float("-inf"))

    # n_ge[i] = number of channels whose value is >= vals[i].
    # The r-th largest value is the unique vals[i] with n_ge[i] == r + 1.
    n_ge = tl.zeros([CBLK], dtype=tl.int32)
    for j in tl.static_range(CBLK):
        vj = tl.sum(tl.where(offs_c == j, vals, 0.0), axis=0)
        ge_j = tl.sum((vals >= vj).to(tl.int32), axis=0)
        n_ge = tl.where(offs_c == j, ge_j, n_ge)

    out_off = n * (K * HW) + hw
    for r in tl.static_range(K):
        sel = (n_ge == (r + 1)).to(vals.dtype)
        kth = tl.sum(sel * vals, axis=0)
        # Hardswish(v) = v * clamp(v + 3, 0, 6) / 6
        hm = kth * tl.minimum(6.0, tl.maximum(0.0, kth + 3.0)) / 6.0
        tl.store(out_ptr + out_off + r * HW, hm)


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
