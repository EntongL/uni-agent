import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _split_triu_stack_kernel(
    x_ptr, out_ptr,
    batch_size, input_dim, split_size,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    # One program per chunk. Computes the full (batch_size, split_size) triu block.
    chunk = tl.program_id(0)
    col_off = chunk * split_size

    rows = tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BLOCK_COLS)

    # Load the (batch_size, split_size) block: x[b, col_off + j]
    # x shape: (batch_size, input_dim)
    x_block = tl.load(
        x_ptr + rows[:, None] * input_dim + col_off + cols[None, :],
        mask=(rows[:, None] < batch_size) & (cols[None, :] < split_size),
        other=0.0,
    )

    # triu: keep element (i, j) if j >= i
    mask_triu = cols[None, :] >= rows[:, None]
    result = tl.where(mask_triu, x_block, 0.0)

    # Output shape: (num_chunks, batch_size, split_size)
    # out[chunk, b, j]
    out_offset = chunk * batch_size * split_size + rows[:, None] * split_size + cols[None, :]
    tl.store(
        out_ptr + out_offset,
        result,
        mask=(rows[:, None] < batch_size) & (cols[None, :] < split_size),
    )


class ModelNew(nn.Module):
    def __init__(self, split_size, split_dim, upper_triangle_dim):
        super().__init__()
        self.split_size = split_size
        self.split_dim = split_dim
        self.upper_triangle_dim = upper_triangle_dim

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        input_dim = x.shape[1]
        num_chunks = input_dim // self.split_size
        out = torch.empty((num_chunks, batch_size, self.split_size),
                          dtype=x.dtype, device=x.device)
        grid = (num_chunks,)
        _split_triu_stack_kernel[grid](
            x, out,
            batch_size, input_dim, self.split_size,
            BLOCK_ROWS=batch_size,
            BLOCK_COLS=self.split_size,
        )
        return out
