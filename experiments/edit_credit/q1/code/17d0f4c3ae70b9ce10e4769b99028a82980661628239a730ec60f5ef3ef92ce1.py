import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(x_ptr, out_ptr, N, repeat,
                                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m_start = pid_m * BLOCK_M
    m_end = tl.minimum(m_start + BLOCK_M, N)

    n_off = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_off < N

    # Gather a BLOCK_M x BLOCK_N tile of input rows [m_start, m_end)
    m_off = m_start + tl.arange(0, BLOCK_M)
    m_mask = m_off < N
    tile = tl.load(x_ptr + m_off[:, None] * N + n_off[None, :],
                   mask=m_mask[:, None] & n_mask[None, :], other=float('inf'))

    # Stable ascending sort along the row axis (dim 0) within the tile.
    # torch.sort is stable; emulate by carrying original index as tie-breaker.
    idx = tl.arange(0, BLOCK_M)
    # We sort the full tile; since m_end <= m_start+BLOCK_M and we masked out
    # of-range with +inf, they sort to the end. For stable ordering among
    # equal values, lower original index comes first (ascending idx).
    # Perform an insertion-style stable sort using a comparison network is
    # expensive; instead use tl.sort on (value, index) packed key.
    # Pack value and index into a single sortable key using bit manipulation
    # is not directly supported, so we do a simple O(BLOCK_M^2) selection sort
    # via repeated argmin which is stable.
    # For BLOCK_M=64 this is fine.
    result = tl.zeros((BLOCK_M, BLOCK_N), dtype=tile.dtype)
    remaining = tl.full((BLOCK_M,), True, dtype=tl.int1)
    for _ in tl.range(0, BLOCK_M):
        # candidate index = first (lowest) index among remaining with min value
        vals = tl.where(remaining, tile, float('inf'))
        minval = tl.min(vals, axis=0)
        # first index achieving minval among remaining
        is_min = remaining & (tile == minval)
        # pick lowest index
        pick = tl.min(tl.where(is_min, idx, BLOCK_M), axis=0)
        result = tl.where(idx[:, None] == pick, tile, result)
        remaining = remaining & (idx != pick)

    tl.store(out_ptr + m_off[:, None] * N + n_off[None, :], result,
             mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _repeat_interleave_kernel(sorted_ptr, out_ptr, N, repeat,
                              BLOCK_N: tl.constexpr):
    # Each program handles one source row r and writes `repeat` output rows.
    r = tl.program_id(0)
    pid_n = tl.program_id(1)

    n_off = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_off < N

    val = tl.load(sorted_ptr + r * N + n_off, mask=n_mask, other=0.0)

    for k in tl.range(0, repeat):
        out_row = r * repeat + k
        tl.store(out_ptr + out_row * N + n_off, val, mask=n_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        repeat = self.repeat_interleave_dimensions
        sorted_buf = torch.empty_like(x)
        out = torch.empty((N * repeat, x.shape[1]), dtype=x.dtype, device=x.device)

        BLOCK_M = 64
        BLOCK_N = 128
        grid_sort = (1, N // BLOCK_N)
        _sort_repeat_interleave_kernel[grid_sort](
            x, sorted_buf, N, repeat,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )

        BLOCK_N2 = 128
        grid_rep = (N, x.shape[1] // BLOCK_N2)
        _repeat_interleave_kernel[grid_rep](
            sorted_buf, out, N, repeat,
            BLOCK_N=BLOCK_N2,
        )
        return out
