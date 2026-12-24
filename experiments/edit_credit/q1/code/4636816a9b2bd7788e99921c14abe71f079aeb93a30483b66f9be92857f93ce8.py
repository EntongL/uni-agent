import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_count_kernel(X, Count, min_value, mask_value, N, BLOCK_SIZE: tl.constexpr):
    # Count, across the whole flattened tensor, how many elements equal
    # mask_value after clamp_min(x, min_value).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs, mask=offs < N)
    xc = tl.maximum(x, min_value)
    hit = (xc == mask_value).to(tl.int32)
    tl.atomic_add(Count, tl.sum(hit, 0))


@triton.jit
def _clamp_masked_select_kernel(X, Out, Count, min_value, mask_value, N,
                                OUT_CAP, BLOCK_SIZE: tl.constexpr):
    # Scatter selected (clamped) values into Out in exact flat order. Each
    # program handles a tile [pid*BS, (pid+1)*BS). For element i the global
    # output slot = (# hits with index < i) + (rank of i among hits in its own
    # tile). The leading hit count is recomputed deterministically per program
    # over [0, pid*BS) (exact for 1D; negligible for this op's sizes).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    tile_mask = offs < N

    x = tl.load(X + offs, mask=tile_mask)
    xc = tl.maximum(x, min_value)
    hit = (xc == mask_value).to(tl.int32)

    # global rank of this element among hits in its own tile (0-based)
    rel = tl.cumsum(hit, 0) - 1

    # deterministic leading count of hits in [0, pid*BLOCK_SIZE)
    tile_start = pid * BLOCK_SIZE
    nlead = tile_start
    lead = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    for b in range(0, tile_start, BLOCK_SIZE):
        lo = b + tl.arange(0, BLOCK_SIZE)
        lm = lo < nlead
        lx = tl.load(X + lo, mask=lm)
        lxc = tl.maximum(lx, min_value)
        lead += (lxc == mask_value).to(tl.int32)
    leadc = tl.sum(lead, 0)

    slot = leadc + rel
    # only scatter when there is at least one hit (keeps empty case a no-op
    # while preserving determinism; no host read needed).
    total = tl.load(Count)
    sel = (hit == 1) & (slot < OUT_CAP) & (total > 0)
    tl.store(Out + slot, xc, mask=sel)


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
        _clamp_count_kernel[grid](x, count, self.min_value, self.mask_value, N,
                                  BLOCK_SIZE=BLOCK_SIZE)
        _clamp_masked_select_kernel[grid](x, out, count, self.min_value,
                                          self.mask_value, N, OUT_CAP,
                                          BLOCK_SIZE=BLOCK_SIZE)
        return out[:count]
