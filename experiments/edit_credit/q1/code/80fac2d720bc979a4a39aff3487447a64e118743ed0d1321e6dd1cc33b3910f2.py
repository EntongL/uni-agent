import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_cumsum_kernel(x_ptr, out_ptr, M, N,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # One program handles a column block (BLOCK_N columns) and computes the
    # inclusive prefix sum along the row axis (dim 0) for those columns.
    pid = tl.program_id(0)
    n_off = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_off < N

    acc = tl.zeros([BLOCK_N], dtype=x_ptr.dtype.element_ty)
    for m in range(0, M, BLOCK_M):
        rows = m + tl.arange(0, BLOCK_M)
        mask = (rows < M)[:, None] & n_mask[None, :]
        ptr = x_ptr + rows[:, None] * N + n_off[None, :]
        tile = tl.load(ptr, mask=mask, other=0.0)
        # torch.round == round-half-to-even (banker's rounding)
        base = tl.floor(tile + 0.5)
        frac = tile - tl.floor(tile)
        is_half = (frac == 0.5) & (base % 2 != 0)
        tile = tl.where(is_half, base - 1, base)
        incl = tl.cumsum(tile, axis=0) + acc[None, :]
        tl.store(out_ptr + rows[:, None] * N + n_off[None, :], incl, mask=mask)
        acc += tl.sum(tile, axis=0)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_M = 16
        grid = (triton.cdiv(N, BLOCK_N),)
        _round_cumsum_kernel[grid](
            x, out, M, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
