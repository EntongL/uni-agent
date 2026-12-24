import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_masked_select_kernel(X, Out, Count, min_value, mask_value, N,
                                OUT_CAP, BLOCK_SIZE: tl.constexpr):
    # Single fused kernel for clamp_min + masked_select. Each program handles a
    # flat tile of X: it clamps to min_value, tests equality with mask_value,
    # computes a deterministic global flat-order output slot, and scatters the
    # selected (clamped) values into Out. The atomic counter in Count ends up
    # equal to the total number of selected elements C, which the caller uses
    # to slice Out[0:C].
    #
    # Because clamp_min(x, min_value) >= min_value, any surviving value equals
    # mask_value, so the surviving set is value-uniform; the exact flat order
    # is still produced deterministically below for generality.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    tile_mask = offs < N

    x = tl.load(X + offs, mask=tile_mask)
    xc = tl.maximum(x, min_value)
    hit = (xc == mask_value).to(tl.int32)

    # 0-based rank of this element among hits within its own tile.
    rel = tl.cumsum(hit, 0) - 1

    # Deterministic leading hit count over the strictly-earlier flat region
    # [0, pid*BLOCK_SIZE), recomputed per program (exact for 1D tensors;
    # negligible for this operator's small element count).
    tile_start = pid * BLOCK_SIZE
    lead = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    for b in range(0, tile_start, BLOCK_SIZE):
        lo = b + tl.arange(0, BLOCK_SIZE)
        lm = lo < tile_start
        lx = tl.load(X + lo, mask=lm)
        lxc = tl.maximum(lx, min_value)
        lead += (lxc == mask_value).to(tl.int32)
    leadc = tl.sum(lead, 0)

    slot = leadc + rel
    sel = (hit == 1) & (slot < OUT_CAP)
    tl.store(Out + slot, xc, mask=sel)
    tl.atomic_add(Count, tl.sum(hit, 0), sem="acq_rel")


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        dev = x.device
        x = x.contiguous()
        N = x.numel()
        OUT_CAP = N
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)

        out = torch.empty((OUT_CAP,), dtype=x.dtype, device=dev)
        count = torch.zeros(1, dtype=torch.int32, device=dev)
        _clamp_masked_select_kernel[grid](x, out, count, self.min_value,
                                          self.mask_value, N, OUT_CAP,
                                          BLOCK_SIZE=BLOCK_SIZE)
        return out[:count]
