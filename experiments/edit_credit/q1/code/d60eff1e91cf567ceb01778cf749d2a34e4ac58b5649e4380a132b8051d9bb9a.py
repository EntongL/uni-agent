import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_min_kernel(
    x_ptr, indices_ptr, out_ptr,
    num_rows, input_dim, index_dim,
    ROWS_PER_BLOCK: tl.constexpr,
    COLS_PER_BLOCK: tl.constexpr,
):
    row_start = tl.program_id(0) * ROWS_PER_BLOCK
    row_offsets = row_start + tl.arange(0, ROWS_PER_BLOCK)
    row_mask = row_offsets < num_rows

    # gather column indices (shared across rows)
    idx = tl.load(indices_ptr + tl.arange(0, COLS_PER_BLOCK))

    # gather x[row, idx] -> (ROWS, COLS)
    gathered = tl.load(
        x_ptr + row_offsets[:, None] * input_dim + idx[None, :],
        mask=row_mask[:, None],
        other=float('inf'),
    )

    row_min = tl.min(gathered, axis=1)

    tl.store(out_ptr + row_offsets, row_min, mask=row_mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, index_dim):
        super().__init__()
        self.index_dim = index_dim

    def forward(self, x, indices):
        x = x.contiguous()
        indices = indices.contiguous()
        num_rows = x.shape[0]
        input_dim = x.shape[1]
        index_dim = indices.shape[0]
        out = torch.empty(num_rows, device=x.device, dtype=x.dtype)

        ROWS_PER_BLOCK = 8
        COLS_PER_BLOCK = triton.next_power_of_2(index_dim)
        grid = ((num_rows + ROWS_PER_BLOCK - 1) // ROWS_PER_BLOCK,)
        _index_select_min_kernel[grid](
            x, indices, out,
            num_rows, input_dim, index_dim,
            ROWS_PER_BLOCK=ROWS_PER_BLOCK,
            COLS_PER_BLOCK=COLS_PER_BLOCK,
        )
        return out
