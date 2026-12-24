import torch
import triton
import triton.language as tl


@triton.jit
def _count_nonzero_masked_fill_kernel(
    x_ptr, out_ptr, M, N, mask_value,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    # Each program handles one column (or a tile of columns).
    # We compute count_nonzero along dim=0 for each column, then
    # masked_fill: if count == 0, fill entire column with mask_value.
    col = tl.program_id(0)
    if col >= N:
        return

    # Load the entire column (M elements) in tiles
    total_nonzero = tl.zeros((), dtype=tl.int32)
    for m_start in range(0, M, BLOCK_M):
        m_offsets = m_start + tl.arange(0, BLOCK_M)
        m_mask = m_offsets < M
        vals = tl.load(x_ptr + m_offsets * N + col, mask=m_mask, other=0.0)
        total_nonzero += tl.sum(tl.where(vals != 0, 1, 0).to(tl.int32))

    # If total_nonzero == 0, fill column with mask_value; else keep original
    if total_nonzero == 0:
        for m_start in range(0, M, BLOCK_M):
            m_offsets = m_start + tl.arange(0, BLOCK_M)
            m_mask = m_offsets < M
            tl.store(out_ptr + m_offsets * N + col, tl.full((BLOCK_M,), mask_value, dtype=x_ptr.dtype.element_ty), mask=m_mask)
    else:
        for m_start in range(0, M, BLOCK_M):
            m_offsets = m_start + tl.arange(0, BLOCK_M)
            m_mask = m_offsets < M
            vals = tl.load(x_ptr + m_offsets * N + col, mask=m_mask, other=0.0)
            tl.store(out_ptr + m_offsets * N + col, vals, mask=m_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, mask_value):
        super().__init__()
        self.mask_value = mask_value

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_M = 64
        grid = (N,)
        _count_nonzero_masked_fill_kernel[grid](
            x, out, M, N, self.mask_value,
            BLOCK_M=BLOCK_M, BLOCK_N=1,
        )
        return out
