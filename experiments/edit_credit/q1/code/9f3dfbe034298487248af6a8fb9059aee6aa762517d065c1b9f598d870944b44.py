import torch
import triton
import triton.language as tl


@triton.jit
def _sort_column_kernel(
    x_ptr, out_ptr, M, N, col,
    BLOCK_M: tl.constexpr,
):
    # Sort a single column (dim 0) in ascending order using iterative
    # min-extraction. Only 1D (BLOCK_M,) temporaries are used.
    rows = tl.arange(0, BLOCK_M)
    row_mask = rows < M
    x = tl.load(x_ptr + rows * N + col, mask=row_mask, other=1e30)

    # Track which source rows have already been placed.
    placed = tl.zeros([BLOCK_M], dtype=tl.int32)

    for pos in range(0, M):
        # Already-placed rows get +inf so they are skipped.
        eff = tl.where(placed == 0, x, 1e30)
        m = tl.min(eff)
        # First source row (lowest index) attaining the min -> stable sort.
        idx = tl.min(tl.where(eff == m, rows, BLOCK_M))
        tl.store(out_ptr + pos * N + col, m)
        placed = tl.where(rows == idx, 1, placed)


@triton.jit
def _repeat_interleave_kernel(
    x_ptr, out_ptr, N, R,
    BLOCK_N: tl.constexpr,
):
    # x is (M, N) sorted. out is (M*R, N). out[i*R + k, n] = x[i, n].
    out_row = tl.program_id(0)
    src_row = out_row // R
    offs_n = tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    x = tl.load(x_ptr + src_row * N + offs_n, mask=n_mask, other=0.0)
    tl.store(out_ptr + out_row * N + offs_n, x, mask=n_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        R = self.repeat_interleave_dimensions
        sorted_x = torch.empty_like(x)
        BLOCK_M = triton.next_power_of_2(M)
        _sort_column_kernel[(N,)](
            x, sorted_x, M, N, tl.arange(0, N),
            BLOCK_M=BLOCK_M,
        )
        out = torch.empty((M * R, N), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _repeat_interleave_kernel[(M * R,)](
            sorted_x, out, N, R,
            BLOCK_N=BLOCK_N,
        )
        return out
