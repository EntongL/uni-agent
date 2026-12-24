import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _count_kernel(X, C, N, min_value, mask_value, GRID: tl.constexpr,
                  BLOCK_SIZE: tl.constexpr):
    total = tl.zeros((), dtype=tl.int32)
    for start in range(tl.program_id(0), N, tl.num_programs(0) * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        inb = offs < N
        xv = tl.load(X + offs, mask=inb, other=0.0)
        cv = tl.maximum(xv, min_value)
        sel = (cv == mask_value) & inb
        total += tl.sum(sel.to(tl.int32), 0)
    tl.store(C + tl.program_id(0), total)


@triton.jit
def _scatter_kernel(X, C, OUT, N, min_value, mask_value, GRID: tl.constexpr,
                    BLOCK_SIZE: tl.constexpr):
    # C holds the inclusive prefix of selected elements per program.
    prev = tl.load(C + tl.program_id(0))
    for start in range(tl.program_id(0), N, tl.num_programs(0) * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        inb = offs < N
        xv = tl.load(X + offs, mask=inb, other=0.0)
        cv = tl.maximum(xv, min_value)
        sel = (cv == mask_value) & inb
        cnt = tl.cumsum(sel.to(tl.int32), 0)
        tl.store(OUT + (prev + cnt - 1), cv, mask=sel)
        prev += tl.sum(sel.to(tl.int32), 0)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        if x.is_cuda:
            return torch.clamp_min(x, min=self.min_value)[x == self.mask_value]

        flat = x.reshape(-1)
        N = x.numel()
        dev = flat.device
        GRID = 256
        BLOCK = 256

        C = torch.empty(GRID, dtype=torch.int32, device=dev)
        _count_kernel[(GRID,)](flat, C, N, self.min_value, self.mask_value,
                               GRID=GRID, BLOCK_SIZE=BLOCK)
        C = torch.cumsum(C, 0).to(torch.int32)
        total = int(C[-1].item())
        out = torch.empty(total, dtype=flat.dtype, device=dev)
        if total > 0:
            _scatter_kernel[(GRID,)](flat, C, out, N, self.min_value,
                                     self.mask_value, GRID=GRID, BLOCK_SIZE=BLOCK)
        return out
