import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rand_like_kernel(X, SPLIT_SIZE, BLOCK_SIZE: tl.constexpr):
    # pid0 -> 0 or 1 : which chunk of x (split along dim=1)
    # pid1 -> row (batch index)
    # pid2 -> col block
    pid0 = tl.program_id(0)
    row = tl.program_id(1)
    colb = tl.program_id(2)

    cols = colb * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col0 = pid0 * SPLIT_SIZE
    mask = cols < SPLIT_SIZE
    ptrs = X + row * (2 * SPLIT_SIZE) + (col0 + cols)
    x = tl.load(ptrs, mask=mask)
    # torch.rand_like -> uniform [0,1)
    offs = row * (2 * SPLIT_SIZE) + (col0 + cols)
    r = tl.rand(offs)
    d = tl.abs(x - r)
    q = tl.where(d < 1.0, 0.5 * d * d, d - 0.5)
    tl.store(ptrs, q, mask=mask)


@triton.jit
def _reduce_kernel(X, OUT, SPLIT_SIZE, ROWS, BLOCK_SIZE: tl.constexpr):
    # pid0 -> 0 or 1 : which chunk
    pid0 = tl.program_id(0)
    base = pid0 * SPLIT_SIZE
    total = tl.zeros((), dtype=tl.float32)
    for row in tl.range(0, ROWS):
        for colb in tl.range(0, SPLIT_SIZE // BLOCK_SIZE):
            cols = colb * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            ptrs = X + row * (2 * SPLIT_SIZE) + (base + cols)
            q = tl.load(ptrs)
            total += tl.sum(q, axis=0)
    out_ptr = OUT + pid0
    val = total / (ROWS * SPLIT_SIZE)
    tl.store(out_ptr, val)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        S = self.split_size
        out = torch.empty((2,), dtype=torch.float32, device=x.device)
        RB = 64
        _rand_like_kernel[(2, B, S // RB)](x, S, BLOCK_SIZE=RB)
        _reduce_kernel[(2,)](x, out, S, B, BLOCK_SIZE=RB)
        return out
