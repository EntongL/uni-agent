import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    REPEAT,
    BLOCK_M: tl.constexpr,
):
    n = tl.program_id(0)

    # Load one column of x as a 1D vector of length M (the sort axis).
    m = tl.arange(0, BLOCK_M)
    xcol = tl.load(x_ptr + m * N + n)

    # In-register ascending sort of the 1D vector via iterative min-extraction.
    # O(M^2) elementwise ops on 1D vectors; no 2D tiles, no wide reductions.
    INF = float('inf')
    remaining = xcol
    sortedv = tl.zeros((BLOCK_M,), dtype=xcol.dtype)
    for rank in range(0, BLOCK_M):
        is_last = (rank == BLOCK_M - 1)
        masked = tl.where(is_last | (m >= rank), remaining, INF)
        mval = tl.min(masked)  # scalar
        first = tl.min(tl.where(masked == mval, m, BLOCK_M))
        chosen = (m == first)
        sortedv = tl.where(chosen, mval, sortedv)
        remaining = tl.where(chosen, INF, remaining)

    # repeat_interleave along dim 0: element rank r -> output rows r*REPEAT .. r*REPEAT+REPEAT-1.
    for r in range(0, BLOCK_M):
        val = tl.sum(tl.where(m == r, sortedv, 0.0))
        for k in range(0, REPEAT):
            tl.store(out_ptr + (r * REPEAT + k) * N + n, val)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M * self.repeat_interleave_dimensions, N), dtype=x.dtype, device=x.device)
        grid = (N,)
        _sort_repeat_interleave_kernel[grid](
            x,
            out,
            M,
            N,
            self.repeat_interleave_dimensions,
            BLOCK_M=M,
        )
        return out
