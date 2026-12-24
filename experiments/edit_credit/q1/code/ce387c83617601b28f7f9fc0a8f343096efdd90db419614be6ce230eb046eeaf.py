import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _split_triu_stack_kernel(
    x_ptr, out_ptr,
    batch_size, input_dim, split_size, split_dim, num_chunks,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, chunk) tile of size BLOCK x BLOCK.
    pid = tl.program_id(0)
    chunk = pid // batch_size
    b = pid % batch_size

    # Column offset of this chunk within the split_dim axis.
    col_off = chunk * split_size

    rows = tl.arange(0, BLOCK)
    cols = tl.arange(0, BLOCK)

    # Load the BLOCK x BLOCK block from x at [b, col_off + cols]
    # x shape: (batch_size, input_dim)
    x_block = tl.load(
        x_ptr + b * input_dim + (col_off + cols)[None, :] + rows[:, None] * 0,
        mask=(rows[:, None] < split_size) & (cols[None, :] < split_size),
        other=0.0,
    )
    # Actually x is 2D: x[b, col]. rows index the row within the block (== col index for square).
    # For triu on a square block, element (i, j) kept if i <= j.
    # Here the block is square of size split_size; row index == col index within block.
    # x[b, col_off + i] for row i, x[b, col_off + j] for col j.
    # We need x[b, col_off + j] for each (i, j).
    # Reload properly: value at (i, j) = x[b, col_off + j]
    j_idx = col_off + cols
    x_vals = tl.load(
        x_ptr + b * input_dim + j_idx[None, :],
        mask=(rows[:, None] < split_size) & (cols[None, :] < split_size),
        other=0.0,
    )
    # triu: keep where i <= j
    mask_triu = rows[:, None] <= cols[None, :]
    result = tl.where(mask_triu, x_vals, 0.0)

    # Output shape: (num_chunks, batch_size, split_size, split_size)
    # out[chunk, b, i, j]
    out_offset = ((chunk * batch_size + b) * split_size + rows[:, None]) * split_size + cols[None, :]
    tl.store(
        out_ptr + out_offset,
        result,
        mask=(rows[:, None] < split_size) & (cols[None, :] < split_size),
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
        out = torch.empty((num_chunks, batch_size, self.split_size, self.split_size),
                          dtype=x.dtype, device=x.device)
        grid = (num_chunks * batch_size,)
        _split_triu_stack_kernel[grid](
            x, out,
            batch_size, input_dim, self.split_size, self.split_dim, num_chunks,
            BLOCK=self.split_size,
        )
        return out
