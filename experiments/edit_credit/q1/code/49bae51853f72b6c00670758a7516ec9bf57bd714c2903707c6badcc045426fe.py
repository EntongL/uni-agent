import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(
    x_ptr, out_ptr, M, N, R,
    BLOCK_M: tl.constexpr,
):
    # Each program handles one column (n = pid).
    n = tl.program_id(0)

    m_idx = tl.arange(0, BLOCK_M)
    mmask = m_idx < M

    # Load the full column as a 1D vector of length BLOCK_M.
    x = tl.load(x_ptr + m_idx * N + n, mask=mmask, other=float('inf'))

    # Stable ascending sort along the column via selection sort.
    # At step i, find the min over rows i..BLOCK_M-1 (valid only), breaking
    # ties by smaller original row index, and move it into position i.
    for i in range(BLOCK_M):
        valid = (m_idx >= i) & mmask
        vals = tl.where(valid, x, float('inf'))
        idxs = tl.where(valid, m_idx.to(tl.int32), BLOCK_M)
        min_val = tl.min(vals)
        tie = (vals == min_val) & valid
        min_idx = tl.min(tl.where(tie, idxs, BLOCK_M))
        # value currently at position i (before overwrite)
        cur_i = tl.min(tl.where(m_idx == i, x, float('inf')))
        x = tl.where(m_idx == i, min_val, x)
        x = tl.where(m_idx == min_idx, cur_i, x)

    # repeat_interleave along dim 0 by R:
    # output row o (0..M*R-1) takes sorted row (o // R).
    o_idx = tl.arange(0, BLOCK_M * R)
    omask = o_idx < (M * R)
    src_row = o_idx // R
    gathered = tl.sum(tl.where(m_idx[None, :] == src_row[:, None], x[None, :], 0.0), axis=1)

    tl.store(out_ptr + o_idx * N + n, gathered, mask=omask)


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
        grid = (N,)
        _sort_repeat_interleave_kernel[grid](
            x, out, M, N, R,
            BLOCK_M=BLOCK_M,
        )
        return out
