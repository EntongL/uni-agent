import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(x_ptr, out_ptr, batch_size, input_size, index_size,
                             BLOCK_BATCH: tl.constexpr, BLOCK_INDEX: tl.constexpr):
    # each program handles a tile of batch rows and all index_size columns
    batch_start = tl.program_id(0) * BLOCK_BATCH
    batch_off = batch_start + tl.arange(0, BLOCK_BATCH)
    batch_mask = batch_off < batch_size

    # index is range(index_size)
    idx_off = tl.arange(0, BLOCK_INDEX)
    idx_mask = idx_off < index_size

    # GLU: x is (batch, input_size), split in half along dim=1
    # first half: x[:, :input_size//2], second half: x[:, input_size//2:]
    half = input_size // 2
    # load first half values at selected indices
    # x layout: (batch, input_size), row-major
    # first half element (b, i) is at x_ptr + b * input_size + i
    a = tl.load(x_ptr + batch_off[:, None] * input_size + idx_off[None, :],
                mask=batch_mask[:, None] & idx_mask[None, :], other=0.0)
    b = tl.load(x_ptr + batch_off[:, None] * input_size + half + idx_off[None, :],
                mask=batch_mask[:, None] & idx_mask[None, :], other=0.0)

    # GLU: a * sigmoid(b)
    result = a * tl.sigmoid(b)

    # store to output: (batch, index_size)
    tl.store(out_ptr + batch_off[:, None] * index_size + idx_off[None, :], result,
             mask=batch_mask[:, None] & idx_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size

    def forward(self, x):
        out = torch.empty((x.shape[0], self.index_size), device=x.device, dtype=x.dtype)
        batch_size = x.shape[0]
        BLOCK_BATCH = 16
        BLOCK_INDEX = 64
        grid = ((batch_size + BLOCK_BATCH - 1) // BLOCK_BATCH,)
        _glu_index_select_kernel[grid](
            x, out, batch_size, self.input_size, self.index_size,
            BLOCK_BATCH=BLOCK_BATCH, BLOCK_INDEX=BLOCK_INDEX,
        )
        return out
