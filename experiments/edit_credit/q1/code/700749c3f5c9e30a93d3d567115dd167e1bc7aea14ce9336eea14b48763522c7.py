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
        tl.store(y_ptr + blk, t, mask=mask)


@triton.jit
def _median_kernel(y_ptr, out_ptr, N, I0, I1,
                   BLOCK_SIZE: tl.constexpr, N_ITERS: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    a = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(0, N_ITERS):
        base = start * BLOCK_SIZE + offs
        mask = base < N
        a = tl.where(mask, tl.load(y_ptr + base, mask=mask), a)

    for w in tl.static_range(6):
        off = 1 << w
        m = tl.where(offs < off, a, 0.0)
        b = tl.where(offs >= off, a, 0.0)
        lo = tl.minimum(m, b)
        hi = tl.maximum(m, b)
        lo = tl.where(offs < off, lo, hi)
        hi = tl.where(offs >= off, lo, hi)
        a = lo + hi

    m0 = tl.min(tl.where(offs <= I0, a, float('inf')))
    m1 = tl.min(tl.where(offs <= I1, a, float('inf')))
    res = (m0 + m1) / 2.0
    tl.store(out_ptr, res)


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

        MB = 4096
        m_iters = (n + MB - 1) // MB
        out = torch.empty((), dtype=torch.float32, device=x.device)
        i0 = (n - 1) // 2
        i1 = n // 2
        _median_kernel[(1,)](y, out, n, i0, i1,
                             BLOCK_SIZE=MB, N_ITERS=m_iters)
        return out
