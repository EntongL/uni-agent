import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(x_ptr, index_ptr, out_ptr,
                             batch_size,
                             HALF_SIZE: tl.constexpr,
                             INDEX_SIZE: tl.constexpr,
                             BLOCK_BATCH: tl.constexpr):
    pid = tl.program_id(0)
    batch_start = pid * BLOCK_BATCH
    batch_offsets = batch_start + tl.arange(0, BLOCK_BATCH)
    batch_mask = batch_offsets < batch_size

    col_offsets = tl.arange(0, HALF_SIZE)
    x_first = tl.load(x_ptr + batch_offsets[:, None] * (2 * HALF_SIZE) + col_offsets[None, :],
                      mask=batch_mask[:, None], other=0.0)
    x_second = tl.load(x_ptr + batch_offsets[:, None] * (2 * HALF_SIZE) + HALF_SIZE + col_offsets[None, :],
                       mask=batch_mask[:, None], other=0.0)

    glu_result = x_first * tl.sigmoid(x_second)  # [BLOCK_BATCH, HALF_SIZE]

    # index_select along dim 1: gather columns according to indices
    idx_offsets = tl.arange(0, INDEX_SIZE)
    indices = tl.load(index_ptr + idx_offsets)  # [INDEX_SIZE]
    # For each index, gather the corresponding column from glu_result
    # Use where-based gathering: for each idx, select the column
    # result[b, i] = glu_result[b, indices[i]]
    # We can do this with a reduction over the HALF_SIZE dimension
    # gathered[b, i] = sum over c of glu_result[b, c] * (c == indices[i])
    # But that's [BLOCK_BATCH, HALF_SIZE, INDEX_SIZE] which is too large
    # Instead, loop over index_size
    for i in range(INDEX_SIZE):
        col_idx = tl.load(index_ptr + i)
        values = tl.sum(tl.where(col_offsets == col_idx, glu_result, 0.0), axis=1)
        tl.store(out_ptr + batch_offsets * INDEX_SIZE + i, values,
                 mask=batch_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.half_size = input_size // 2
        self.index = torch.tensor(range(index_size))

    def forward(self, x):
        batch_size = x.shape[0]
        out = torch.empty((batch_size, self.index_size), device=x.device, dtype=x.dtype)
        BLOCK_BATCH = 128
        grid = ((batch_size + BLOCK_BATCH - 1) // BLOCK_BATCH,)
        _glu_index_select_kernel[grid](
            x, self.index, out,
            batch_size,
            HALF_SIZE=self.half_size,
            INDEX_SIZE=self.index_size,
            BLOCK_BATCH=BLOCK_BATCH,
        )
        return out
