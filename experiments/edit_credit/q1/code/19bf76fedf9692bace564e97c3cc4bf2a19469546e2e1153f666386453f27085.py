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

    # Process one column at a time to keep block size small
    for col in range(HALF_SIZE):
        x_first_val = tl.load(x_ptr + batch_offsets * (2 * HALF_SIZE) + col,
                              mask=batch_mask, other=0.0)
        x_second_val = tl.load(x_ptr + batch_offsets * (2 * HALF_SIZE) + HALF_SIZE + col,
                               mask=batch_mask, other=0.0)
        glu_val = x_first_val * tl.sigmoid(x_second_val)

        # Check if this column is in the index list
        # Since index = [0, 1, ..., INDEX_SIZE-1], column col is selected if col < INDEX_SIZE
        if col < INDEX_SIZE:
            tl.store(out_ptr + batch_offsets * INDEX_SIZE + col, glu_val,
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
        BLOCK_BATCH = 32
        grid = ((batch_size + BLOCK_BATCH - 1) // BLOCK_BATCH,)
        _glu_index_select_kernel[grid](
            x, self.index, out,
            batch_size,
            HALF_SIZE=self.half_size,
            INDEX_SIZE=self.index_size,
            BLOCK_BATCH=BLOCK_BATCH,
        )
        return out
