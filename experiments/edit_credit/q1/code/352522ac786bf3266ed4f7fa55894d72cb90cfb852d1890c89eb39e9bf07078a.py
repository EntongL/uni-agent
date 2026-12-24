import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_gather_hardswish_kernel(
    X_ptr,
    Out_ptr,
    NCHW_N,
    NCHW_C,
    NCHW_H,
    NCHW_W,
    topk_k,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    b = row // NCHW_C
    c = row % NCHW_C

    base = X_ptr + (b * NCHW_C + c) * (NCHW_H * NCHW_W)
    offs = tl.arange(0, BLOCK)
    mask = offs < (NCHW_H * NCHW_W)

    # Gathered (sorted-descending) top-k values
    v0 = tl.full((), -float("inf"), tl.float32)
    v1 = tl.full((), -float("inf"), tl.float32)
    v2 = tl.full((), -float("inf"), tl.float32)
    i0 = tl.full((), -1, tl.int32)
    i1 = tl.full((), -1, tl.int32)
    i2 = tl.full((), -1, tl.int32)

    for _ in range(0, topk_k):
        x = tl.load(base + offs, mask=mask, other=-float("inf"))
        m = mask & (offs != i0) & (offs != i1) & (offs != i2)
        v = tl.max(tl.where(m, x, -float("inf")))
        idx = tl.argmax(tl.where(m, x, -float("inf")), axis=0).to(tl.int32)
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

    obase = Out_ptr + (b * NCHW_C + c) * topk_k
    tl.store(obase + 0, hs0)
    tl.store(obase + 1, hs1)
    tl.store(obase + 2, hs2)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.num_channels = num_channels
        self.topk_k = topk_k

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((N, C, self.topk_k), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(H * W)
        _topk_gather_hardswish_kernel[(N * C,)](
            x,
            out,
            N,
            C,
            H,
            W,
            self.topk_k,
            BLOCK=BLOCK,
        )
        return out
