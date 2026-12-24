import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_kernel(x_ptr, y_ptr, N, N_BLOCKS, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nblocks = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_SIZE)
    for start in range(pid, N_BLOCKS, nblocks):
        blk = start * BLOCK_SIZE + offs
        mask = blk < N
        v = tl.load(x_ptr + blk, mask=mask, other=0.0)
        e = tl.exp(-2.0 * v)
        t = (1.0 - e) / (1.0 + e)
        # clamp tanh output to the closed interval [-1, 1]
        t = tl.minimum(t, 1.0)
        t = tl.maximum(t, -1.0)
        tl.store(y_ptr + blk, t, mask=mask)


@triton.jit
def _median_kernel(y_ptr, out_ptr, N, I0, I1,
                   BLOCK_SIZE: tl.constexpr, N_ITERS: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    # Load all N values into a register tile (N <= BLOCK_SIZE).
    a = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(0, N_ITERS):
        base = start * BLOCK_SIZE + offs
        mask = base < N
        a = tl.where(mask, tl.load(y_ptr + base, mask=mask), a)

    # In-place bottom-up merge sort (ascending).
    for width in tl.static_range(1, 12):
        w = 1 << width
        base = offs - (offs % (2 * w))
        i0 = base + offs % w
        i1 = i0 + w
        a0 = tl.where(i0 < N, tl.load(y_ptr + i0, mask=i0 < N), 0.0)
        a1 = tl.where(i1 < N, tl.load(y_ptr + i1, mask=i1 < N), 0.0)
        lo = tl.minimum(a0, a1)
        hi = tl.maximum(a0, a1)
        tl.store(y_ptr + i0, lo, mask=i0 < N)
        tl.store(y_ptr + i1, hi, mask=i1 < N)
    tl.debug_barrier()

    # Select the order statistics at I0 and I1 from the sorted buffer.
    sel0 = tl.where(offs == I0, tl.load(y_ptr + offs, mask=offs < N), 0.0)
    sel1 = tl.where(offs == I1, tl.load(y_ptr + offs, mask=offs < N), 0.0)
    v0 = tl.max(sel0)
    v1 = tl.max(sel1)
    tl.store(out_ptr, (v0 + v1) / 2.0)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        y = torch.empty_like(x)

        BLOCK_SIZE = 1024
        n_blocks = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
        grid = 256
        if grid > n_blocks:
            grid = max(1, n_blocks)
        _tanh_kernel[(grid,)](x, y, n, n_blocks, BLOCK_SIZE=BLOCK_SIZE)

        # Single-program median: N <= BLOCK_SIZE (power of two).
        MB = 4096
        m_iters = (n + MB - 1) // MB
        out = torch.empty((), dtype=torch.float32, device=x.device)
        i0 = (n - 1) // 2
        i1 = n // 2
        _median_kernel[(1,)](y, out, n, i0, i1,
                             BLOCK_SIZE=MB, N_ITERS=m_iters)
        return out
