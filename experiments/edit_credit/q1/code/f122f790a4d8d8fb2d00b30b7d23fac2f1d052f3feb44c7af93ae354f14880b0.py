import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _equal_multiply_kernel(X, Y, OUT, N, BLOCK_SIZE: tl.constexpr):
    # Single fused kernel. Each program first computes the GLOBAL
    # torch.equal(x, y) flag by scanning the whole tensor, then writes
    # y * flag into OUT for its own tile.
    # Phase 1: global all-equal reduction over the full tensor.
    all_eq = 1
    for start in tl.range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        y = tl.load(Y + offs, mask=mask)
        eq = tl.where(mask, (x == y).to(tl.int32), 1)
        all_eq = all_eq & tl.min(eq)
    # Phase 2: write y * flag for this program's tile.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    y = tl.load(Y + offs, mask=mask)
    res = y * all_eq
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(y)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _equal_multiply_kernel[grid](x, y, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
