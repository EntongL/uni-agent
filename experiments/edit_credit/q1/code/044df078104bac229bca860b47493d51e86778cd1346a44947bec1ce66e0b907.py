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
    # One program per (n, h, w). C is contiguous in memory, so the channel
    # slice for a fixed (n, h, w) is the contiguous run [base + c*HW] over c.
    # torch.topk(x, k, dim=1) returns indices of the k largest channel values;
    # torch.gather(x, 1, indices) recovers exactly those k values, so we compute
    # the k largest channel values (descending) and apply Hardswish to each.
    # The reference returns a full (N, C, H, W) tensor; the k values are placed
    # in channel slots 0..K-1 (the rest of the buffer is pre-zeroed).
    pid = tl.program_id(0)
    HW = H * W
    n = pid // HW
    hw = pid % HW
    base = n * (C * HW) + hw

    offs_c = tl.arange(0, CBLK)
    mask_c = offs_c < C
    vals = tl.load(x_ptr + base + offs_c * HW, mask=mask_c, other=float('-inf'))

    for k in tl.static_range(K):
        m = tl.max(vals, axis=0)
        hm = m * tl.maximum(0.0, m + 3.0) / 6.0
        tl.store(out_ptr + base + k * HW, hm)
        # remove the element equal to m (first occurrence) for the next rank
        eq = (vals == m)
        idx_eq = tl.argmax(eq.to(tl.int32), axis=0)
        vals = tl.where(offs_c == idx_eq, float('-inf'), vals)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.num_channels = num_channels
        self.topk_k = topk_k

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.zeros((N, C, H, W), device=x.device, dtype=x.dtype)
        CBLK = triton.next_power_of_2(C)
        grid = (N * H * W,)
        _channel_topk_gather_hardswish_kernel[grid](
            x, out, N, C, H, W, self.topk_k, CBLK=CBLK
        )
        return out
