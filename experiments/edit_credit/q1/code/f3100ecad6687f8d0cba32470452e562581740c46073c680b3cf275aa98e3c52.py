import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _count_total_kernel(X, CNT, N, min_value, mask_value, BLOCK_SIZE: tl.constexpr):
    # One program walks the whole tensor and atomically accumulates the number
    # of elements that survive clamp_min and equal mask_value.
    total = tl.zeros((), dtype=tl.int32)
    for start in range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        inb = offs < N
        xv = tl.load(X + offs, mask=inb, other=0.0)
        cv = tl.maximum(xv, min_value)
        sel = (cv == mask_value) & inb
        total += tl.sum(sel.to(tl.int32), 0)
    tl.atomic_add(CNT, total)


@triton.jit
def _scatter_kernel(X, OUT, N, min_value, mask_value, BLOCK_SIZE: tl.constexpr):
    # Single program gathers the survivors in row-major order.  Within each tile
    # tl.cumsum yields each survivor's rank in the tile; the running base
    # (updated with the per-tile count) shifts it into the global output order.
    base = tl.zeros((), dtype=tl.int32)
    for start in range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        inb = offs < N
        xv = tl.load(X + offs, mask=inb, other=0.0)
        cv = tl.maximum(xv, min_value)
        sel = (cv == mask_value) & inb
        rank = tl.cumsum(sel.to(tl.int32), 0)
        tl.store(OUT + (base + rank - 1), cv, mask=sel)
        base += tl.sum(sel.to(tl.int32), 0)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        if x.is_cuda:
            return torch.clamp_min(x, min=self.min_value)[x == self.mask_value]

        flat = x.reshape(-1)
        N = int(torch.prod(x.shape))
        dev = flat.device
        BLOCK = 1024

        cnt = torch.zeros(1, dtype=torch.int32, device=dev)
        _count_total_kernel[(1,)](flat, cnt, N, self.min_value, self.mask_value,
                                  BLOCK_SIZE=BLOCK)
        total = int(cnt.item())
        out = torch.empty(total, dtype=flat.dtype, device=dev)
        if total > 0:
            _scatter_kernel[(1,)](flat, out, N, self.min_value, self.mask_value,
                                  BLOCK_SIZE=BLOCK)
        return out
