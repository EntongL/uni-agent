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
    h = hw // W
    w = hw % W

    # x[b, c, h, w] for all c  ->  X_ptr + ((b*C + c)*H + h)*W + w
    c_offs = tl.arange(0, BLOCK)
    c_mask = c_offs < C
    ptrs = X_ptr + (b * C * HW + c_offs * HW + hw)

    v0 = tl.full((), -float("inf"), tl.float32)
    v1 = tl.full((), -float("inf"), tl.float32)
    v2 = tl.full((), -float("inf"), tl.float32)
    i0 = tl.full((), -1, tl.int32)
    i1 = tl.full((), -1, tl.int32)
    i2 = tl.full((), -1, tl.int32)

    for _ in tl.static_range(topk_k):
        x = tl.load(ptrs, mask=c_mask, other=-float("inf"))
        m = c_mask & (c_offs != i0) & (c_offs != i1) & (c_offs != i2)
        xsel = tl.where(m, x, -float("inf"))
        v = tl.max(xsel)
        idx = tl.argmax(xsel, axis=0).to(tl.int32)
        v0 = tl.where(v > v0, v, v0)
        i0 = tl.where(v > v0, idx, i0)
        v1 = tl.where(v > v1, v, v1)
        i1 = tl.where(v > v1, idx, i1)
        v2 = tl.where(v > v2, v, v2)
        i2 = tl.where(v > v2, idx, i2)

    # Stable sort of the 3 (value, index) pairs in descending value order.
    sv0 = v0
    si0 = i0
    if v1 > sv0:
        sv0 = v1
        si0 = i1
        v1 = v0
        i1 = i0
    if v2 > v1:
        v2 = v1
        i2 = i1
        v1 = v0
        i1 = i0
    if v1 > sv0:
        v1 = sv0
        i1 = si0
        sv0 = v1
        si0 = i1

    # Hardswish: x * relu6(x + 3) / 6
    hs0 = sv0 * tl.maximum(tl.minimum(sv0 + 3.0, 6.0), 0.0) / 6.0
    hs1 = v1 * tl.maximum(tl.minimum(v1 + 3.0, 6.0), 0.0) / 6.0
    hs2 = v2 * tl.maximum(tl.minimum(v2 + 3.0, 6.0), 0.0) / 6.0

    # out[b, k, h, w] for all k  ->  Out_ptr + ((b*K + k)*H + h)*W + w
    k_offs = tl.arange(0, topk_k)
    ovals = tl.where(
        k_offs == 0, hs0,
        tl.where(k_offs == 1, hs1, hs2),
    )
    tl.store(Out_ptr + (b * topk_k * HW + k_offs * HW + hw), ovals)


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
