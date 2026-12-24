import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(
    x_ptr, out_ptr, M, N, R,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    n0 = pid * BLOCK_N
    nmask = (n0 + tl.arange(0, BLOCK_N)) < N

    # Load the full column (all M rows) for this block of columns.
    m_idx = tl.arange(0, BLOCK_M)
    mmask = m_idx < M
    x = tl.load(x_ptr + m_idx[:, None] * N + (n0 + tl.arange(0, BLOCK_N))[None, :],
                mask=mmask[:, None] & nmask[None, :], other=float('inf'))

    # Stable ascending sort along the M (row) axis using a simple selection
    # over the loaded block. BLOCK_M covers the whole column (M <= BLOCK_M).
    # We perform an insertion-sort style stable sort via repeated min extraction.
    # For stability we break ties by original row index.
    # Build a value/index pair and sort by (value, index).
    # Use a simple O(BLOCK_M^2) selection sort which is stable.
    for i in range(BLOCK_M):
        # find min position among i..BLOCK_M-1
        rem = tl.arange(0, BLOCK_M)
        valid = (rem >= i) & mmask
        # candidate values and indices
        vals = tl.where(valid, x, float('inf'))
        idxs = tl.where(valid, rem, BLOCK_M)
        # stable: prefer smaller index on ties
        # compute key = value; on tie choose smaller index
        min_val = tl.min(vals)
        tie_mask = (vals == min_val) & valid
        min_idx = tl.min(tl.where(tie_mask, idxs, BLOCK_M))
        # swap x[i] with x[min_idx]
        new_x = tl.where(rem == i, tl.min(tl.where(rem == min_idx, x, 0.0)), x)
        new_x = tl.where(rem == min_idx, min_val, new_x)
        x = new_x

    # Now x is sorted ascending along rows.
    # repeat_interleave along dim 0 by R: output row = sorted_row * R + k
    # out has shape (M*R, N). For each output row o, source row = o // R.
    o_idx = tl.arange(0, BLOCK_M * R)
    omask = o_idx < (M * R)
    src_row = o_idx // R
    src_mask = (src_row < BLOCK_M) & mmask
    # gather sorted value for src_row
    # x is indexed by m_idx (0..BLOCK_M-1). We need x[src_row].
    # Build a gather: for each output row, pick x at src_row.
    gathered = tl.sum(tl.where((m_idx[None, :] == src_row[:, None]) & src_mask[:, None],
                               x[None, :], 0.0), axis=1)
    tl.store(out_ptr + o_idx[:, None] * N + (n0 + tl.arange(0, BLOCK_N))[None, :],
             gathered[:, None] * tl.broadcast_to(nmask[None, :], (BLOCK_M * R, BLOCK_N)),
             mask=omask[:, None] & nmask[None, :])


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((M * R, N), dtype=x.dtype, device=x.device)
        BLOCK_M = _next_pow2(M)
        BLOCK_N = 32
        grid = (triton.cdiv(N, BLOCK_N),)
        _sort_repeat_interleave_kernel[grid](
            x, out, M, N, R,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
