import torch
import triton
import triton.language as tl


@triton.jit
def _bitonic_sort(x, m_idx, M, BLOCK_M: tl.constexpr):
    # Stable ascending sort of the 1D vector x (length BLOCK_M) over the first
    # M valid entries, via a bitonic sorting network.  No scalar loop: only
    # O(BLOCK_M * log BLOCK_M) vector ops, so register usage stays bounded.
    m0 = m_idx
    for k in tl.static_range(1, BLOCK_M):
        for j in tl.static_range(k - 1, 0, -1):
            d = (1 << j)
            for i in tl.static_range(0, d, 2):
                a = (m0 + i)
                b = (m0 + i + d)
                am = a < M
                bm = b < M
                va = tl.min(tl.where(m_idx == a, x, float('inf')))
                vb = tl.min(tl.where(m_idx == b, x, float('inf')))
                # direction: ascending if (a | d) == a, else descending
                asc = (a | d) == a
                if asc:
                    lo = tl.minimum(va, vb)
                    hi = tl.maximum(va, vb)
                else:
                    lo = tl.maximum(va, vb)
                    hi = tl.minimum(va, vb)
                x = tl.where(m_idx == a, lo, x)
                x = tl.where(m_idx == b, hi, x)
    return x


@triton.jit
def _sort_repeat_interleave_kernel(
    x_ptr, out_ptr, M, N, R,
    BLOCK_M: tl.constexpr, BLOCK_OUT: tl.constexpr,
):
    # Each program handles one column (n = pid).
    n = tl.program_id(0)

    m_idx = tl.arange(0, BLOCK_M)
    mmask = m_idx < M

    # Load the full column as a 1D vector of length BLOCK_M.
    x = tl.load(x_ptr + m_idx * N + n, mask=mmask, other=float('inf'))

    # Stable ascending sort along the column.
    x = _bitonic_sort(x, m_idx, M, BLOCK_M)

    # repeat_interleave along dim 0 by R:
    # output row o (0..M*R-1) takes sorted row (o // R).
    o_idx = tl.arange(0, BLOCK_OUT)
    omask = o_idx < (M * R)
    src_row = o_idx // R
    gathered = tl.sum(
        tl.where(m_idx[None, :] == src_row[:, None], x[None, :], 0.0), axis=1)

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
        BLOCK_OUT = _next_pow2(M * R)
        grid = (N,)
        _sort_repeat_interleave_kernel[grid](
            x, out, M, N, R,
            BLOCK_M=BLOCK_M, BLOCK_OUT=BLOCK_OUT,
        )
        return out
