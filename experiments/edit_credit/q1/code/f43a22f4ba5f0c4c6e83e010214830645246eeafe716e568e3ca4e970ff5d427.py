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
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    n_start = pid_n * BLOCK_N
    n_offs = n_start + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N

    # Load full column (M rows) for each of the BLOCK_N columns.
    # M is small (64); load all rows at once.
    m_offs = tl.arange(0, BLOCK_M)
    m_mask = m_offs < M
    mask = m_mask[:, None] & n_mask[None, :]

    col = tl.load(x_ptr + m_offs[:, None] * N + n_offs[None, :], mask=mask, other=0.0)

    # Sort each column ascending along dim 0.
    # tl.sort sorts along the last axis by default; we want along axis 0.
    # Transpose so the column becomes the last axis, sort, then transpose back.
    col_t = tl.trans(col)  # shape (BLOCK_N, BLOCK_M)
    sorted_t = tl.sort(col_t)  # sorts along last axis (M)
    sorted_col = tl.trans(sorted_t)  # shape (BLOCK_M, BLOCK_N)

    # repeat_interleave along dim 0: each row r repeated REPEAT times.
    # out row index = r * REPEAT + k for k in [0, REPEAT)
    # We write output rows. Output has M*REPEAT rows.
    # For each input row r (0..M-1), write to output rows r*REPEAT .. r*REPEAT+REPEAT-1.
    # Loop over output row blocks.
    out_rows = M * REPEAT
    # We handle BLOCK_M input rows at a time; each produces BLOCK_M*REPEAT output rows.
    # Simpler: iterate over each input row r and scatter.
    # Use a loop over r.
    for r in range(0, M):
        val = tl.sum(tl.where(m_offs == r, sorted_col, 0.0), axis=0)
        for k in tl.range(0, REPEAT):
            out_row = r * REPEAT + k
            tl.store(
                out_ptr + out_row * N + n_offs,
                val,
                mask=n_mask,
            )


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M * self.repeat_interleave_dimensions, N), dtype=x.dtype, device=x.device)
        BLOCK_N = 128
        grid = (triton.cdiv(N, BLOCK_N),)
        _sort_repeat_interleave_kernel[grid](
            x,
            out,
            M,
            N,
            self.repeat_interleave_dimensions,
            BLOCK_M=M,
            BLOCK_N=BLOCK_N,
        )
        return out
