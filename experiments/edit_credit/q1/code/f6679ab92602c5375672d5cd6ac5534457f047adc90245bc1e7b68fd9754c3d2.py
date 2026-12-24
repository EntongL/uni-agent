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
    BLOCK_OUT: tl.constexpr,
):
    pid_n = tl.program_id(0)
    n_start = pid_n * BLOCK_N
    n_offs = n_start + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N

    m_offs = tl.arange(0, BLOCK_M)
    m_mask = m_offs < M
    mask = m_mask[:, None] & n_mask[None, :]

    col = tl.load(x_ptr + m_offs[:, None] * N + n_offs[None, :], mask=mask, other=float('-inf'))
    # Work in (BLOCK_N, BLOCK_M): rows = columns of x, last axis = M (the sort axis).
    c = tl.trans(col)  # (BLOCK_N, BLOCK_M)

    # In-register ascending sort along the M axis via iterative min-extraction.
    # O(M * log M) bit-select ops; no large intermediates, no data-dependent branches.
    INF = float('inf')
    remaining = c
    for rank in range(0, M):
        idx = tl.arange(0, M)
        is_last = (rank == M - 1)
        masked = tl.where(is_last | (idx >= rank), remaining, INF)
        mval = tl.min(masked, axis=1)  # (BLOCK_N,)
        # keep the element that equals the running minimum; tie-break by lowest index
        match = (masked == mval[:, None])
        first = tl.min(tl.where(match, idx[None, :], M), axis=1)
        chosen = (idx[None, :] == first[:, None])
        c = tl.where(chosen, mval[:, None], c)
        remaining = tl.where(chosen, INF, remaining)

    sorted_col = tl.trans(c)  # (BLOCK_M, BLOCK_N)

    # repeat_interleave along dim 0: output row o -> source row o // REPEAT.
    OUT_ROWS = M * REPEAT
    o_offs = tl.arange(0, BLOCK_OUT)
    for o_start in range(0, OUT_ROWS, BLOCK_OUT):
        o = o_start + o_offs
        o_mask = o < OUT_ROWS
        r_idx = o // REPEAT
        sel = (m_offs[None, :] == r_idx[:, None])  # (BLOCK_OUT, BLOCK_M)
        gathered = tl.sum(sel[:, :, None].to(sorted_col.dtype) * sorted_col[None, :, :], axis=1)
        tl.store(
            out_ptr + o[:, None] * N + n_offs[None, :],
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
            BLOCK_OUT=16,
        )
        return out
