import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_masked_select_kernel(
    x_ptr, cnt_ptr, out_ptr,
    numel, min_value, mask_value,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused clamp_min + masked_select in one pass.

    For every element of the (flattened) input tensor:
        y = max(x, min_value)            # torch.clamp_min
        keep = (y == mask_value)         # mask = x == mask_value after clamp
    Kept elements are scattered, in original (row-major) order, into the first
    `total` positions of `out`.  `total` is the block-local count of kept
    elements and is written to `cnt_ptr` (scalar); the host then slices
    out[:total] which exactly equals torch.masked_select(clamp_min(x, mn), mask).

    The store target is `pid*BLOCK_SIZE + (pos - 1)` where pos is the block-local
    exclusive cumsum of `keep`; because kept positions are exactly
    {0,1,...,total-1}, the first `total` global slots are densely filled in order
    and the remainder are unused.  No uninitialized memory is ever read.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offs < numel
    x = tl.load(x_ptr + offs, mask=valid, other=float("-inf"))
    y = tl.maximum(x, min_value)
    keep = (y == mask_value) & valid
    keep_i = keep.to(tl.int32)
    # Exclusive scan: pos[k] = number of kept elements strictly before k in block.
    pos = tl.cumsum(keep_i, 0) - 1
    total = tl.sum(keep_i, 0)
    tl.store(cnt_ptr, total)
    tl.store(out_ptr + pid * BLOCK_SIZE + pos, y, mask=keep)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        x = x.contiguous()
        numel = x.numel()
        device = x.device
        if numel == 0:
            return x.flatten()[:0]
        BLOCK = 1024
        grid = (triton.cdiv(numel, BLOCK),)
        cnt = torch.zeros(1, dtype=torch.int32, device=device)
        out = torch.empty(numel, dtype=x.dtype, device=device)
        _clamp_min_masked_select_kernel[grid](
            x, cnt, out, numel,
            float(self.min_value), float(self.mask_value),
            BLOCK_SIZE=BLOCK,
        )
        total = int(cnt.item())
        return out[:total]
