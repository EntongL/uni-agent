import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(
    x_ptr, out_ptr, M, N, R, out_rows,
    BLOCK_M: tl.constexpr, CHUNK: tl.constexpr,
):
    # Each program handles one column (n = pid) and one CHUNK-row output block.
    n = tl.program_id(0)
    c = tl.program_id(1)

    m_idx = tl.arange(0, BLOCK_M)
    mmask = m_idx < M

    # Load the full column as a 1D vector of length BLOCK_M.
    x = tl.load(x_ptr + m_idx * N + n, mask=mmask, other=float('inf'))

    # Stable ascending sort along the column via selection sort (1D only).
    # After this, x[i] holds the i-th smallest value of the column.
    # BLOCK_M is a fixed constexpr (== M for the canonical 64-row input).
    for i in range(BLOCK_M):
        valid = (m_idx >= i) & mmask
        vals = tl.where(valid, x, float('inf'))
        idxs = tl.where(valid, m_idx.to(tl.int32), BLOCK_M)
        min_val = tl.min(vals)
        tie = (vals == min_val) & valid
        min_idx = tl.min(tl.where(tie, idxs, BLOCK_M))
        cur_i = tl.min(tl.where(m_idx == i, x, float('inf')))
        x = tl.where(m_idx == i, min_val, x)
        x = tl.where(m_idx == min_idx, cur_i, x)

    # repeat_interleave along dim 0 by R, written in CHUNK-row blocks.
    # Output row o maps to source row o // R, whose sorted value is x[o // R].
    # Select each element with a scalar reduction (no [CHUNK, BLOCK_M] gather
    # buffer, which overflows the on-chip unified buffer on BiSheng).
    for k in range(CHUNK):
        o = c * CHUNK + k
        ok = o < out_rows
        srow = o // R
        v = tl.min(tl.where(m_idx == srow, x, float('inf')))
        tl.store(out_ptr + o * N + n, v, mask=ok)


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
        out_rows = M * R
        out = torch.empty((out_rows, N), dtype=x.dtype, device=x.device)
        BLOCK_M = _next_pow2(M)
        CHUNK = 32
        n_chunks = (out_rows + CHUNK - 1) // CHUNK
        grid = (N, n_chunks)
        _sort_repeat_interleave_kernel[grid](
            x, out, M, N, R, out_rows,
            BLOCK_M=BLOCK_M, CHUNK=CHUNK,
        )
        return out
