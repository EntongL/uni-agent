import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(x_ptr, out_ptr, index_ptr,
                             batch_size, half_size, index_size,
                             BLOCK_BATCH: tl.constexpr, BLOCK_INDEX: tl.constexpr):
    pid = tl.program_id(0)
    # Each program handles a tile of batch rows
    batch_start = pid * BLOCK_BATCH
    batch_off = batch_start + tl.arange(0, BLOCK_BATCH)
    batch_mask = batch_off < batch_size

    # Load index values
    index_off = tl.arange(0, BLOCK_INDEX)
    index_mask = index_off < index_size
    indices = tl.load(index_ptr + index_off, mask=index_mask, other=0)

    # GLU: x is (batch, 2*half_size), output = x[:, :half] * sigmoid(x[:, half:])
    # Then index_select on dim 1 with indices
    # For each batch row and each index, load x[batch, index] and x[batch, half + index]
    # x layout: (batch_size, 2*half_size), row-major
    # x[batch, col] is at x_ptr + batch * (2*half_size) + col

    # Load the two halves for the selected indices
    # x_left[batch, idx] = x[batch, indices[idx]]
    # x_right[batch, idx] = x[batch, half_size + indices[idx]]
    col_left = indices  # shape (BLOCK_INDEX,)
    col_right = half_size + indices  # shape (BLOCK_INDEX,)

    # Load: (BLOCK_BATCH, BLOCK_INDEX)
    left = tl.load(x_ptr + batch_mask[:, None] * (2 * half_size) + col_left[None, :],
                   mask=batch_mask[:, None] & index_mask[None, :], other=0.)
    right = tl.load(x_ptr + batch_mask[:, None] * (2 * half_size) + col_right[None, :],
                    mask=batch_mask[:, None] & index_mask[None, :], other=0.)

    # GLU: left * sigmoid(right)
    result = left * tl.sigmoid(right)

    # Store to output: (batch_size, index_size)
    tl.store(out_ptr + batch_off[:, None] * index_size + index_off[None, :],
             result, mask=batch_mask[:, None] & index_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.half_size = input_size // 2
        self.index = torch.tensor(range(index_size), requires_grad=False)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], self.index_size), device=x.device, dtype=x.dtype)
        batch_size = x.shape[0]
        BLOCK_BATCH = 32
        BLOCK_INDEX = 64
        grid = ((batch_size + BLOCK_BATCH - 1) // BLOCK_BATCH,)
        _glu_index_select_kernel[grid](
            x, out, self.index,
            batch_size, self.half_size, self.index_size,
            BLOCK_BATCH=BLOCK_BATCH, BLOCK_INDEX=BLOCK_INDEX,
        )
        return out
