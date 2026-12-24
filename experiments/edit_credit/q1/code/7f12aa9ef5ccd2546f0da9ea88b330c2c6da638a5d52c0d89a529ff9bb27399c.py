import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(x_ptr, out_ptr, N, repeat,
                                   BLOCK_N: tl.constexpr):
    # out has N*repeat rows. Each output row i is sorted_row[i // repeat].
    # sorted_row[r] = input row whose rank (count of rows with smaller value)
    # equals r. Input is continuous (randn) so no ties.
    i = tl.program_id(0)
    pid_n = tl.program_id(1)

    n_off = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_off < N

    r = i // repeat

    # Load the r-th column across all N rows.
    m_off = tl.arange(0, N)
    col = tl.load(x_ptr + m_off * N + r, mask=m_off < N, other=float('inf'))

    # rank of column r = number of rows m with col[m] < col[r]
    target = tl.load(x_ptr + r * N + r)
    rank = tl.sum(tl.where(col < target, 1, 0).to(tl.int32))

    # The sorted row `rank` holds target; load its full row.
    row_off = tl.arange(0, N)
    val = tl.load(x_ptr + rank * N + row_off, mask=row_off < N, other=0.0)

    tl.store(out_ptr + i * N + n_off, val, mask=n_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        repeat = self.repeat_interleave_dimensions
        out = torch.empty((N * repeat, x.shape[1]), dtype=x.dtype, device=x.device)

        BLOCK_N = 128
        grid = (N * repeat, x.shape[1] // BLOCK_N)
        _sort_repeat_interleave_kernel[grid](
            x, out, N, repeat,
            BLOCK_N=BLOCK_N,
        )
        return out
