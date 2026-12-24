import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _my_tanh(v):
    e = tl.exp(-2.0 * v)
    return (1.0 - e) / (1.0 + e)


@triton.jit
def _bounds_kernel(x_ptr, out_ptr, N_ELEMENTS: tl.constexpr, N_BLOCKS,
                   BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_size = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_SIZE)
    my_min = tl.full((), float('inf'), dtype=tl.float32)
    my_max = tl.full((), float('-inf'), dtype=tl.float32)
    for start in range(pid, N_BLOCKS, block_size):
        blk = start * BLOCK_SIZE + offs
        mask = blk < N_ELEMENTS
        v = tl.load(x_ptr + blk, mask=mask, other=float('inf'))
        v = _my_tanh(v)
        my_min = tl.minimum(my_min, tl.min(v))
        my_max = tl.maximum(my_max, tl.max(v))
    tl.atomic_min(out_ptr + 0, my_min)
    tl.atomic_max(out_ptr + 1, my_max)


@triton.jit
def _median_kernel(x_ptr, out_ptr, N_ELEMENTS: tl.constexpr, N_BLOCKS,
                   MIN_VAL, MAX_VAL, I0: tl.constexpr, I1: tl.constexpr,
                   K: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_size = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_SIZE)
    lo = MIN_VAL
    hi = MAX_VAL
    for _ in range(K):
        mid = (lo + hi) / 2.0
        cl = tl.zeros((), dtype=tl.int64)
        cless = tl.zeros((), dtype=tl.int64)
        for start in range(pid, N_BLOCKS, block_size):
            blk = start * BLOCK_SIZE + offs
            mask = blk < N_ELEMENTS
            v = tl.load(x_ptr + blk, mask=mask, other=float('inf'))
            v = _my_tanh(v)
            cl += tl.sum(tl.where(v <= mid, 1, 0).to(tl.int64))
            cless += tl.sum(tl.where(v < mid, 1, 0).to(tl.int64))
        tl.atomic_add(out_ptr + 0, cl)
        tl.atomic_add(out_ptr + 1, cless)
    a = tl.load(out_ptr + 0)
    b = tl.load(out_ptr + 1)
    mid = (lo + hi) / 2.0
    v0 = tl.where(a > I0, mid, lo)
    v1 = tl.where(b > I1, hi, mid)
    res = (v0 + v1) / 2.0
    tl.store(out_ptr + 2, res.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        n_blocks = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
        grid = 256
        if grid > n_blocks:
            grid = max(1, n_blocks)

        bounds = torch.empty(2, dtype=torch.float32, device=x.device)
        bounds[0] = float('inf')
        bounds[1] = float('-inf')
        _bounds_kernel[(grid,)](x, bounds, n_elements, n_blocks,
                                BLOCK_SIZE=BLOCK_SIZE)

        buf = torch.empty(3, dtype=torch.float32, device=x.device)
        buf[0] = 0.0
        buf[1] = 0.0
        buf[2] = 0.0
        K = 50
        _median_kernel[(grid,)](x, buf, n_elements, n_blocks,
                                bounds[0].item(), bounds[1].item(),
                                (n_elements - 1) // 2, n_elements // 2,
                                K, BLOCK_SIZE=BLOCK_SIZE)

        out = torch.empty((), dtype=x.dtype, device=x.device)
        out[()] = buf[2].to(x.dtype)
        return out
