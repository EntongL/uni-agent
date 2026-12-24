import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_row(x_ptr, out_ptr, idx_ptr,
                  M, N,
                  BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = row * N

    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    e = tl.erf(x)
    j = offs.to(tl.int32)

    for r in tl.range(N):
        e_r = tl.sum(tl.where(offs == r, e, 0.0))
        # rank of position r: number of positions j with e_j < e_r, or equal
        # and strictly earlier (stable ascending). 1D reduction -> UB-safe.
        less = (e < e_r)
        tie = (e == e_r) & (j < r)
        rank = tl.sum((less | tie).to(tl.int32))

        tl.store(out_ptr + base + rank, e_r)
        tl.store(idx_ptr + base + rank, r)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, N = x.shape
        out = torch.empty_like(x)
        idx = torch.empty((M, N), device=x.device, dtype=torch.int64)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _erf_sort_row[(M,)](x, out, idx, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out, idx
