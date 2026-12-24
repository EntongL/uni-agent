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
    batch_off = batch_start + tl.arange(0, BLOCK_BATCH)
    batch_mask = batch_off < batch_size

    # Load index values: INDEX_SIZE elements
    idx_off = tl.arange(0, INDEX_SIZE)
    indices = tl.load(index_ptr + idx_off)

    # Load the two halves for all batches in this block
    # x layout: (batch_size, 2*HALF_SIZE)
    col_off = tl.arange(0, HALF_SIZE)
    x_first = tl.load(x_ptr + batch_off[:, None] * (2 * HALF_SIZE) + col_off[None, :],
                      mask=batch_mask[:, None], other=0.0)
    x_second = tl.load(x_ptr + batch_off[:, None] * (2 * HALF_SIZE) + HALF_SIZE + col_off[None, :],
                       mask=batch_mask[:, None], other=0.0)

    # GLU: first * sigmoid(second)
    glu_result = x_first * tl.sigmoid(x_second)  # (BLOCK_BATCH, HALF_SIZE)

    # Index select: result[b, k] = glu_result[b, indices[k]]
    # match: (HALF_SIZE, INDEX_SIZE)
    match = (col_off[:, None] == indices[None, :])  # (HALF_SIZE, INDEX_SIZE)
    # result: (BLOCK_BATCH, INDEX_SIZE)
    result = tl.sum(glu_result[:, :, None] * match[None, :, :].to(glu_result.dtype), axis=1)

    tl.store(out_ptr + batch_off[:, None] * INDEX_SIZE + idx_off[None, :],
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
            batch_size,
            HALF_SIZE=self.half_size,
            INDEX_SIZE=self.index_size,
            BLOCK_BATCH=BLOCK_BATCH,
        )
        return out
