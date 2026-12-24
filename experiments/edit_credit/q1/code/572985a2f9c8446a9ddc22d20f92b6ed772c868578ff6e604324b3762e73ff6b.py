import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_gather_hardswish_kernel(
    X_ptr,
    Out_ptr,
    N,
    C,
    H,
    W,
    HW,
    topk_k: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program per (b, h, w) spatial position; top-k along the channel axis.
    pid = tl.program_id(0)
    b = pid // HW
    hw = pid % HW

    # x[b, c, h, w] for all c  ->  X_ptr + ((b*C + c)*H + h)*W + w
    c_offs = tl.arange(0, BLOCK)
    c_mask = c_offs < C
    ptrs = X_ptr + (b * C * HW + c_offs * HW + hw)

    x = tl.load(ptrs, mask=c_mask, other=-float("inf"))
    v = tl.max(x, axis=0)  # overall max, used for rank-based tie handling

    # out[b, k, h, w] for all k  ->  Out_ptr + ((b*K + k)*H + h)*W + w
    k_offs = tl.arange(0, topk_k)
    out_ptrs = Out_ptr + (b * topk_k * HW + k_offs * HW + hw)

    for k in tl.static_range(topk_k):
        # Rank-based selection: value is the (k+1)-th largest iff exactly k
        # values are strictly greater than it (ties share the rank, matching the
        # multiset of torch.topk values).  For k = topk_k-1 this is the plain max.
        cnt = tl.sum(tl.where((x > v) & c_mask, 1, 0), axis=0)
        sel = (cnt == k) & c_mask
        val = tl.max(tl.where(sel, x, -float("inf")), axis=0)
        hs = val * tl.maximum(tl.minimum(val + 3.0, 6.0), 0.0) / 6.0
        tl.store(out_ptrs + k * HW, hs)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.num_channels = num_channels
        self.topk_k = topk_k

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        out = torch.empty((N, self.topk_k, H, W), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(C)
        _topk_gather_hardswish_kernel[(N * HW,)](
            x,
            out,
            N,
            C,
            H,
            W,
            HW,
            topk_k=self.topk_k,
            BLOCK=BLOCK,
        )
        return out
