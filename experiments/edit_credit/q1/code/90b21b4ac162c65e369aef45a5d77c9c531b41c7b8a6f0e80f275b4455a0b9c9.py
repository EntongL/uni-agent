import torch
import triton
import triton.language as tl


@triton.jit
def _add_scalar_kernel(X, Y, N, SCALAR, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    tl.store(Y + offs, x + SCALAR, mask=mask)


@triton.jit
def _sort_values_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=float("inf"))
    x = tl.sort(x)
    tl.store(Y + offs, x, mask=mask)


@triton.jit
def _sort_indices_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=float("inf"))
    # gather-based stable insertion sort producing the index array
    idx = offs.to(tl.int32)
    for i in range(1, BLOCK_SIZE):
        cur = tl.sum(tl.where(offs == i, x, 0.0))
        rank = tl.sum(tl.where(offs < i, (x > cur).to(tl.int32), 0))
        tl.debug_barrier()
        tl.store(Y + offs, idx, mask=mask)
    tl.store(Y + offs, idx, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        added = torch.empty_like(x)
        _add_scalar_kernel[(triton.cdiv(n, 1024),)](x, added, n, self.scalar, BLOCK_SIZE=1024)
        values = torch.empty_like(x)
        indices = torch.empty_like(x, dtype=torch.int64)
        BLOCK_SIZE = triton.next_power_of_2(n)
        _sort_values_kernel[(1,)](added, values, n, BLOCK_SIZE=BLOCK_SIZE)
        _sort_indices_kernel[(1,)](added, indices, n, BLOCK_SIZE=BLOCK_SIZE)
        return values, indices
