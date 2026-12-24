import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(x_ptr, index_ptr, out_ptr,
                             batch_size, half_size, index_size,
                             BLOCK_BATCH: tl.constexpr):
    pid = tl.program_id(0)
    batch_start = pid * BLOCK_BATCH
    batch_off = batch_start + tl.arange(0, BLOCK_BATCH)
    batch_mask = batch_off < batch_size

    # Load index values: index_size elements
    idx_off = tl.arange(0, index_size)
    indices = tl.load(index_ptr + idx_off)

    # For each batch row, compute GLU: x[:, :half] * sigmoid(x[:, half:])
    # Then select columns given by indices
    # Result shape: (batch_size, index_size)
    # x layout: (batch_size, 2*half_size)
    # first half: x[batch, 0:half_size]
    # second half: x[batch, half_size:2*half_size]

    # Load the two halves for all batches in this block
    # Shape: (BLOCK_BATCH, half_size)
    col_off = tl.arange(0, half_size)
    x_first = tl.load(x_ptr + batch_off[:, None] * (2 * half_size) + col_off[None, :],
                      mask=batch_mask[:, None], other=0.0)
    x_second = tl.load(x_ptr + batch_off[:, None] * (2 * half_size) + half_size + col_off[None, :],
                       mask=batch_mask[:, None], other=0.0)

    # GLU: first * sigmoid(second)
    glu_result = x_first * tl.sigmoid(x_second)  # (BLOCK_BATCH, half_size)

    # Index select: for each index value, pick the column
    # indices shape: (index_size,)
    # We need glu_result[batch, indices[k]] for each k
    # Use gather via where or just load with computed indices
    # Since index_size and half_size are small, we can do elementwise
    # result[batch, k] = glu_result[batch, indices[k]]
    # Load using indices as column offsets
    result = tl.load(x_ptr + batch_off[:, None] * (2 * half_size) + 0,  # dummy to avoid issue
                     mask=batch_mask[:, None], other=0.0)

    # Actually, let's compute directly:
    # For each (batch, k) pair, result = glu_result[batch, indices[k]]
    # We can do this by indexing into glu_result
    # Since glu_result is a register tensor (BLOCK_BATCH, half_size),
    # and we want to select columns given by indices,
    # we can use a reduction-free approach:
    # result[b, k] = sum over c of glu_result[b, c] * (c == indices[k])

    # Simpler: just compute the result directly
    # result shape: (BLOCK_BATCH, index_size)
    # For each k in index_size, result[:, k] = glu_result[:, indices[k]]
    # We can load from a temporary or compute via comparison

    # Build result by selecting columns
    # Create a mask matrix: (BLOCK_BATCH, index_size, half_size) -> too large
    # Instead: result[b,k] = glu_result[b, indices[k]]
    # Use tl.where with broadcasting

    # indices_expanded: (1, index_size) -> broadcast to (BLOCK_BATCH, index_size)
    # col_expanded: (half_size, 1) -> broadcast to (BLOCK_BATCH, index_size)
    # match = (col_expanded == indices_expanded) -> (half_size, index_size)
    # result = sum(glu_result[:, :, None] * match[None, :, :], axis=1)

    # This is O(BLOCK_BATCH * half_size * index_size) which is fine for small sizes
    match = (col_off[:, None] == indices[None, :])  # (half_size, index_size)
    # glu_result: (BLOCK_BATCH, half_size)
    # result: (BLOCK_BATCH, index_size)
    result = tl.sum(glu_result[:, :, None] * match[None, :, :].to(glu_result.dtype), axis=1)

    tl.store(out_ptr + batch_off[:, None] * index_size + idx_off[None, :],
             result, mask=batch_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.half_size = input_size // 2
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)

    def forward(self, x):
        out = torch.empty((x.shape[0], self.index_size), device=x.device, dtype=x.dtype)
        batch_size = x.shape[0]
        BLOCK_BATCH = 128
        grid = ((batch_size + BLOCK_BATCH - 1) // BLOCK_BATCH,)
        _glu_index_select_kernel[grid](
            x, self.index, out,
            batch_size, self.half_size, self.index_size,
            BLOCK_BATCH=BLOCK_BATCH,
        )
        return out
