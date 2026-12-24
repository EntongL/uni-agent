import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(x_ptr, index_ptr, out_ptr,
                             batch_size, half_size, index_size,
                             BLOCK_BATCH: tl.constexpr, BLOCK_INDEX: tl.constexpr):
    pid = tl.program_id(0)
    # Each program handles a tile of batch x index
    batch_off = pid * BLOCK_BATCH
    batch_mask = (batch_off + tl.arange(0, BLOCK_BATCH)) < batch_size
    batch_idx = batch_off + tl.arange(0, BLOCK_BATCH)

    # Load index values
    index_off = tl.arange(0, BLOCK_INDEX)
    index_mask = index_off < index_size
    indices = tl.load(index_ptr + index_off, mask=index_mask, other=0)

    # x shape: (batch_size, 2 * half_size)
    # GLU: output = x[:, :half] * sigmoid(x[:, half:])
    # Then index_select on dim 1 with indices
    # For each batch b and index i: out[b, i] = x[b, indices[i]] * sigmoid(x[b, half_size + indices[i]])

    # Load x[:, indices] and x[:, half_size + indices]
    # x[b, col] is at x_ptr + b * (2 * half_size) + col
    x_cols = indices  # shape (BLOCK_INDEX,)
    x_base = batch_idx[:, None] * (2 * half_size)  # shape (BLOCK_BATCH, 1)

    # Load first half values: x[b, indices[i]]
    x_first = tl.load(x_ptr + x_base + x_cols[None, :],
                      mask=batch_mask[:, None] & index_mask[None, :], other=0.)
    # Load second half values: x[b, half_size + indices[i]]
    x_second = tl.load(x_ptr + x_base + half_size + x_cols[None, :],
                       mask=batch_mask[:, None] & index_mask[None, :], other=0.)

    # GLU: first * sigmoid(second)
    result = x_first * tl.sigmoid(x_second)

    # Store to out: out[b, i] = result
    out_cols = tl.arange(0, BLOCK_INDEX)
    tl.store(out_ptr + batch_idx[:, None] * index_size + out_cols[None, :],
             result,
             mask=batch_mask[:, None] & index_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.half_size = input_size // 2
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)

    def forward(self, x):
        batch_size = x.shape[0]
        index_size = self.index_size
        half_size = self.half_size

        out = torch.empty((batch_size, index_size), device=x.device, dtype=x.dtype)

        BLOCK_BATCH = 128
        BLOCK_INDEX = 64

        grid = ((batch_size + BLOCK_BATCH - 1) // BLOCK_BATCH,)
        _glu_index_select_kernel[grid](
            x, self.index, out,
            batch_size, half_size, index_size,
            BLOCK_BATCH=BLOCK_BATCH, BLOCK_INDEX=BLOCK_INDEX,
        )
        return out
