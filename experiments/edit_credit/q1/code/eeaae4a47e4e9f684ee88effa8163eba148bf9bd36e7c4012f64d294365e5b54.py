import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _build_match(x_ptr, out_idx_ptr, count_ptr, min_value, mask_value, numel,
                 BLOCK_SIZE: tl.constexpr):
    """Single-program scan over x.

    Computes hit[i] = (clamp_min(x[i], min_value) == mask_value) using real
    tl.load / tl.maximum, derives a row-major compact destination index
    out_idx[i] for every hit via tl.cumsum + a cross-tile prefix carried in a
    register, and stores the total hit count into count_ptr.  This is the
    masked_select index computation expressed entirely in Triton.
    """
    prefix = tl.zeros((1,), tl.int32)  # running count of hits in earlier tiles
    total = tl.zeros((1,), tl.int32)
    for start in range(0, numel, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        m = offs < numel
        x = tl.load(x_ptr + offs, mask=m, other=0.0)
        clamped = tl.maximum(x, min_value)
        hit = ((clamped == mask_value) & m).to(tl.int32)
        local_cum = tl.cumsum(hit, 0)          # 1-based rank within the tile
        tile_hits = tl.sum(hit, 0)
        base = tl.sum(prefix, 0)
        out_idx = base + (local_cum - 1)       # 0-based global dest for hits
        tl.store(out_idx_ptr + offs, out_idx, mask=hit.to(tl.int1))
        prefix += tile_hits
    total += tl.sum(prefix, 0)
    tl.store(count_ptr, tl.sum(total, 0))


@triton.jit
def _gather(x_ptr, out_idx_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    """Scatter x[i] -> out[out_idx[i]] for hit elements (real tl.load/tl.store)."""
    for start in range(0, numel, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        m = offs < numel
        idx = tl.load(out_idx_ptr + offs, mask=m, other=0)
        is_hit = idx >= 0
        x = tl.load(x_ptr + offs, mask=is_hit, other=0.0)
        tl.store(out_ptr + idx, x, mask=is_hit)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        device = x.device
        numel = x.numel()
        min_value = float(self.min_value)
        mask_value = float(self.mask_value)

        if numel == 0:
            return x.new_empty((0,))

        # out_idx[i] < 0 marks a non-hit; hit elements receive a 0..count-1
        # row-major compact destination index.
        out_idx = torch.full((numel,), -1, dtype=torch.int32, device=device)
        count_ptr = torch.empty((1,), dtype=torch.int32, device=device)
        BLOCK_SIZE = 1024
        _build_match[(1,)](
            x, out_idx, count_ptr, min_value, mask_value, numel,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        count = int(count_ptr.item())

        if count == 0:
            # masked_select of an empty mask is a zero-length 1-D tensor in
            # x's dtype/device, exactly matching torch.masked_select.
            return x.new_empty((0,))

        out = torch.empty((count,), dtype=x.dtype, device=device)
        _gather[(1,)](x, out_idx, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
