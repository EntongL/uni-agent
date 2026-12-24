import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _compute_isin_row(
    x_ptr,
    elem_ptr,
    row_hit_ptr,
    N,
    E,
    x_stride_m,
    x_stride_n,
    BLOCK_N: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """
    One program per row of x. Checks all N elements in that row against E elements.
    Stores 1 to row_hit_ptr[pid] if any match found, else 0.
    """
    row = tl.program_id(0)

    n_idx = tl.arange(0, BLOCK_N)
    # Loop over n in tiles if N > BLOCK_N, but N=128 and BLOCK_N=128 so one tile
    n_mask = n_idx < N

    x_ptrs = x_ptr + row * x_stride_m + n_idx * x_stride_n
    x_row = tl.load(x_ptrs, mask=n_mask, other=float('nan'))  # (BLOCK_N,)

    any_hit = tl.zeros((BLOCK_N,), dtype=tl.int32)

    for e0 in range(0, E, BLOCK_E):
        e_idx = e0 + tl.arange(0, BLOCK_E)
        e_mask = e_idx < E
        e_vals = tl.load(elem_ptr + e_idx, mask=e_mask, other=float('nan'))  # (BLOCK_E,)

        # (BLOCK_N, BLOCK_E) comparison
        eq = (x_row[:, None] == e_vals[None, :]).to(tl.int32)
        col_max = tl.max(eq, axis=1)  # (BLOCK_N,)
        any_hit = any_hit | col_max

    row_result = tl.max(any_hit)
    tl.store(row_hit_ptr + row, row_result)


@triton.jit
def _reduce_rows_to_scalar(
    row_hit_ptr,
    out_ptr,
    M,
    BLOCK_M: tl.constexpr,
):
    """Reduce M row-hits to a single scalar."""
    m_idx = tl.arange(0, BLOCK_M)
    m_mask = m_idx < M
    hits = tl.load(row_hit_ptr + m_idx, mask=m_mask, other=0)
    result = tl.max(hits)
    tl.store(out_ptr, result)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x, elements):
        M, N = x.shape
        E = elements.shape[0]
        device = x.device

        x_c = x.contiguous()
        elem_c = elements.contiguous()

        BLOCK_N = 128
        BLOCK_E = 32

        # Phase 1: one program per row
        row_hits = torch.empty(M, dtype=torch.int32, device=device)
        _compute_isin_row[(M,)](
            x_c, elem_c, row_hits,
            N, E,
            x_c.stride(0), x_c.stride(1),
            BLOCK_N=BLOCK_N,
            BLOCK_E=BLOCK_E,
        )

        # Phase 2: reduce M values to scalar
        out = torch.empty(1, dtype=torch.int32, device=device)
        BLOCK_M = triton.next_power_of_2(M)
        if BLOCK_M < 16:
            BLOCK_M = 16
        _reduce_rows_to_scalar[(1,)](
            row_hits, out, M,
            BLOCK_M=BLOCK_M,
        )

        return out.reshape(()).to(torch.bool)
