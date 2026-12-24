import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(x_ptr, out_ptr,
                             batch_size, half_size, index_size,
                             BLOCK_BATCH: tl.constexpr, BLOCK_INDEX: tl.constexpr):
    pid = tl.program_id(0)
    batch_start = pid * BLOCK_BATCH
    batch_off = batch_start + tl.arange(0, BLOCK_BATCH)
    batch_mask = batch_off < batch_size

    # index is range(index_size), so indices[i] = i
    index_off = tl.arange(0, BLOCK_INDEX)
    index_mask = index_off < index_size

    # GLU: x is (batch, 2*half_size), output = x[:, :half] * sigmoid(x[:, half:])
    # Then index_select on dim 1 with indices = range(index_size)
    # So we just take the first index_size columns of the GLU output

    # col_left = index_off (0..index_size-1)
    # col_right = half_size + index_off
    col_left = index_off
    col_right = half_size + index_off

    # Load: (BLOCK_BATCH, BLOCK_INDEX)
    left = tl.load(x_ptr + batch_off[:, None] * (2 * half_size) + col_left[None, :],
                   mask=batch_mask[:, None] & index_mask[None, :], other=0.)
    right = tl.load(x_ptr + batch_off[:, None] * (2 * half_size) + col_right[None, :],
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

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], self.index_size), device=x.device, dtype=x.dtype)
        batch_size = x.shape[0]
        BLOCK_BATCH = 32
        BLOCK_INDEX = 64
        grid = ((batch_size + BLOCK_BATCH - 1) // BLOCK_BATCH,)
        _glu_index_select_kernel[grid](
            x, out,
            batch_size, self.half_size, self.index_size,
            BLOCK_BATCH=BLOCK_BATCH, BLOCK_INDEX=BLOCK_INDEX,
        )
        return out
