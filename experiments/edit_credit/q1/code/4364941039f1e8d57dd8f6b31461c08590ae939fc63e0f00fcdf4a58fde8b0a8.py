import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _split_triu_stack_kernel(
    x_ptr, out_ptr,
    batch_size, input_dim, split_size,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    chunk = pid // batch_size
    b = pid % batch_size

    col_off = chunk * split_size

    rows = tl.arange(0, BLOCK)
    cols = tl.arange(0, BLOCK)

    # Load the row of x for this batch: x[b, col_off : col_off + split_size]
    # This is a 1D load of shape [BLOCK]
    x_row = tl.load(
        x_ptr + b * input_dim + col_off + cols,
        mask=cols < split_size,
        other=0.0,
    )
    # Broadcast to 2D: x_row[j] for each (i, j)
    x_vals = x_row[None, :]

    # triu: keep where i <= j
    mask_triu = rows[:, None] <= cols[None, :]
    result = tl.where(mask_triu, x_vals, 0.0)

    # Output shape: (num_chunks, batch_size, split_size, split_size)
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
            batch_size, input_dim, self.split_size,
            BLOCK=self.split_size,
        )
        return out
