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

    m_offs = tl.arange(0, BLOCK_M)
    m_mask = m_offs < M
    mask = m_mask[:, None] & n_mask[None, :]

    col = tl.load(x_ptr + m_offs[:, None] * N + n_offs[None, :], mask=mask, other=0.0)

    # Sort each column ascending along dim 0.
    col_t = tl.trans(col)  # (BLOCK_N, BLOCK_M)
    sorted_t = tl.sort(col_t)  # sort along last axis (M)
    sorted_col = tl.trans(sorted_t)  # (BLOCK_M, BLOCK_N)

    # repeat_interleave along dim 0: input row r -> output rows r*REPEAT .. r*REPEAT+REPEAT-1
    for r in range(0, M):
        row_mask = (m_offs == r)[:, None] & n_mask[None, :]
        val = tl.sum(tl.where(row_mask, sorted_col, 0.0), axis=0)
        for k in tl.range(0, REPEAT):
            out_row = r * REPEAT + k
            tl.store(out_ptr + out_row * N + n_offs, val, mask=n_mask)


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
