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

    # Output has M*REPEAT rows. For output row o, source row r = o // REPEAT.
    # Process output rows in blocks of BLOCK_OUT.
    OUT_ROWS = M * REPEAT
    BLOCK_OUT: tl.constexpr = BLOCK_M
    for o_start in range(0, OUT_ROWS, BLOCK_OUT):
        o_offs = o_start + tl.arange(0, BLOCK_OUT)
        o_mask = o_offs < OUT_ROWS
        r_idx = o_offs // REPEAT  # source row for each output row
        # gather sorted_col rows: for each output row, pick sorted_col[r_idx]
        # (BLOCK_OUT, BLOCK_M, BLOCK_N) is too big; instead build via where on r axis.
        # sel[i, m] = 1 if m == r_idx[i]
        sel = (m_offs[None, :] == r_idx[:, None])  # (BLOCK_OUT, BLOCK_M)
        # gather: sum over m of sel * sorted_col[m, n]
        gathered = tl.sum(sel[:, :, None].to(sorted_col.dtype) * sorted_col[None, :, :], axis=1)
        tl.store(
            out_ptr + o_offs[:, None] * N + n_offs[None, :],
            gathered,
            mask=o_mask[:, None] & n_mask[None, :],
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
