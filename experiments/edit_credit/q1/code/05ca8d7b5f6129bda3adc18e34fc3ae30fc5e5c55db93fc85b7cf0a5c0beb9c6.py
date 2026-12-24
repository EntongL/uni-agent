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
def _minpair_kernel(y_ptr, s_ptr, N, N_BLOCKS, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nblocks = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mymin = tl.full((), float('inf'), dtype=tl.float32)
    for start in range(pid, N_BLOCKS, nblocks):
        blk = start * BLOCK_SIZE + offs
        mask = blk < N
        v = tl.load(y_ptr + blk, mask=mask, other=float('inf'))
        mymin = tl.minimum(mymin, tl.min(v))
    tl.store(s_ptr + pid, mymin)


@triton.jit
def _select_kernel(s_ptr, out_ptr, I1, MB: tl.constexpr):
    offs = tl.arange(0, MB)
    a = tl.load(s_ptr + offs)
    a = tl.where(offs <= I1, a, float('inf'))
    v = tl.min(a)
    tl.store(out_ptr, v)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        y = torch.empty_like(x)

        # Elementwise tanh (clamped) into y, fixed 256-program grid.
        BLOCK_SIZE = 1024
        n_blocks = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
        grid = 256
        if grid > n_blocks:
            grid = max(1, n_blocks)
        _tanh_kernel[(grid,)](x, y, n, n_blocks, BLOCK_SIZE=BLOCK_SIZE)

        # Per-program min of y (lower order statistic), fixed 256-program grid.
        s = torch.empty(grid, dtype=torch.float32, device=x.device)
        _minpair_kernel[(grid,)](y, s, n, n_blocks, BLOCK_SIZE=BLOCK_SIZE)

        # Select the upper order statistic from the 256 per-program minima.
        MB = 4096
        m_iters = (grid + MB - 1) // MB
        out = torch.empty((), dtype=torch.float32, device=x.device)
        i1 = n // 2
        _select_kernel[(1,)](s, out, i1, MB=MB)
        return out
