import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_masked_select_kernel(
    x_ptr, out_ptr, cnt_ptr, min_value, mask_value, n_elem,
    BLOCK_SIZE: tl.constexpr,
):
    # Deterministic single-program compact that mirrors
    # torch.masked_select(torch.clamp_min(x, min_value), x == mask_value).
    #
    # torch.clamp_min is the elementwise max(x, min_value).  The mask selects
    # positions where the clamped value equals mask_value, and masked_select
    # gathers those values in row-major order into a 1-D tensor.
    #
    # One program walks the flattened tensor in tiles.  For each tile it
    # computes the local keep flags, derives the exclusive per-element prefix
    # (local rank) with tl.cumsum, adds the running global count to get the
    # destination offset, and scatters the clamped value there.  No atomics and
    # no cross-program ordering are needed, so the compacted order is exact.
    running = 0
    for start in tl.range(0, n_elem, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        inb = offs < n_elem
        x = tl.load(x_ptr + offs, mask=inb, other=0.0)
        c = tl.maximum(x, min_value)          # clamp_min(x, min_value)
        keep = (c == mask_value) & inb
        # exclusive prefix: number of kept elements strictly before this lane.
        excl = tl.cumsum(keep.to(tl.int32), 0) - keep.to(tl.int32)
        tl.store(out_ptr + (running + excl), c, mask=keep)
        running += tl.sum(keep.to(tl.int32), 0)
    tl.store(cnt_ptr, running)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        xf = x.contiguous().flatten()
        n_elem = xf.numel()
        device = xf.device
        out = torch.empty((n_elem,), dtype=xf.dtype, device=device)
        cnt = torch.zeros((1,), dtype=torch.int32, device=device)
        _clamp_min_masked_select_kernel[(1,)](
            xf, out, cnt,
            self.min_value, self.mask_value, n_elem,
            BLOCK_SIZE=1024,
        )
        k = int(cnt.item())
        return out[:k]
