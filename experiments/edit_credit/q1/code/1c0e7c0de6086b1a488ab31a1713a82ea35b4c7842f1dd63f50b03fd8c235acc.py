import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_logical_and_kernel(
    X_ptr,
    ELEM_ptr,
    OUT_ptr,
    n_rows,
    n_cols,
    n_elem,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_ELEM: tl.constexpr,
):
    row = tl.program_id(0)
    col_start = tl.program_id(1) * BLOCK_SIZE

    col_offsets = col_start + tl.arange(0, BLOCK_SIZE)
    col_mask = col_offsets < n_cols

    x_vals = tl.load(X_ptr + row * n_cols + col_offsets, mask=col_mask, other=0.0)

    # Load all elements and check membership via broadcast comparison
    e_offsets = tl.arange(0, BLOCK_ELEM)
    e_mask = e_offsets < n_elem
    e_vals = tl.load(ELEM_ptr + e_offsets, mask=e_mask, other=float('inf'))

    # x_vals shape: (BLOCK_SIZE,), e_vals shape: (BLOCK_ELEM,)
    # broadcast: x_vals[:, None] == e_vals[None, :] -> (BLOCK_SIZE, BLOCK_ELEM)
    x_bcast = tl.broadcast_to(x_vals[:, None], (BLOCK_SIZE, BLOCK_ELEM))
    e_bcast = tl.broadcast_to(e_vals[None, :], (BLOCK_SIZE, BLOCK_ELEM))
    eq_matrix = x_bcast == e_bcast
    # mask out-of-range elements so they don't contribute
    eq_matrix = tl.where(e_mask[None, :], eq_matrix, False)
    isin_result = tl.max(tl.where(eq_matrix, 1, 0), axis=1).to(tl.int1)

    x_eq_1 = (x_vals == 1)
    out = x_eq_1 & isin_result

    tl.store(OUT_ptr + row * n_cols + col_offsets, out.to(tl.int8), mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x):
        x = x.contiguous()
        n_rows, n_cols = x.shape
        n_elem = self.elements.shape[0]
        self.elements = self.elements.contiguous()

        out = torch.empty((n_rows, n_cols), device=x.device, dtype=torch.bool)

        BLOCK_SIZE = 128
        # next power of 2 >= n_elem, ensure at least 16
        BLOCK_ELEM = triton.next_power_of_2(n_elem)
        if BLOCK_ELEM < 16:
            BLOCK_ELEM = 16

        grid = (n_rows, triton.cdiv(n_cols, BLOCK_SIZE))
        _isin_logical_and_kernel[grid](
            x,
            self.elements,
            out,
            n_rows,
            n_cols,
            n_elem,
            BLOCK_SIZE=BLOCK_SIZE,
            BLOCK_ELEM=BLOCK_ELEM,
        )

        return out
