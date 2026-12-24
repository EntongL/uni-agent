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
    batch_offsets = batch_start + tl.arange(0, BLOCK_BATCH)
    batch_mask = batch_offsets < batch_size

    # Load x tiles: [BLOCK_BATCH, half_size] for both halves
    # x is [batch_size, 2*half_size], GLU dim=1 splits along dim 1
    # first half: x[:, 0:half_size], second half: x[:, half_size:2*half_size]
    col_offsets = tl.arange(0, half_size)
    x_first = tl.load(x_ptr + batch_offsets[:, None] * (2 * half_size) + col_offsets[None, :],
                      mask=batch_mask[:, None], other=0.0)
    x_second = tl.load(x_ptr + batch_offsets[:, None] * (2 * half_size) + half_size + col_offsets[None, :],
                       mask=batch_mask[:, None], other=0.0)

    # GLU: output = first * sigmoid(second)
    glu_result = x_first * tl.sigmoid(x_second)  # [BLOCK_BATCH, half_size]

    # index_select along dim 1
    indices = tl.load(index_ptr + tl.arange(0, index_size))  # [index_size]
    # For each batch row, gather columns according to indices
    # result [BLOCK_BATCH, index_size]
    for idx_i in range(index_size):
        col_idx = tl.load(index_ptr + idx_i)
        values = tl.sum(tl.where(col_offsets == col_idx, glu_result, 0.0), axis=1)
        tl.store(out_ptr + batch_offsets * index_size + idx_i, values,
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
            batch_size, self.half_size, self.index_size,
            BLOCK_BATCH=BLOCK_BATCH,
        )
        return out
