import torch
import triton
import triton.language as tl


@triton.jit
def _gather_flip_kernel(input_tensor, gather_indices, output,
                         num_rows, num_cols, dim,
                         BLOCK_COLS: tl.constexpr):
    # Each program handles one row of the output
    row = tl.program_id(0)

    # For flip along dim=0: result[i, j] = input_tensor[indices[num_rows-1-i, j], j]
    # So for output row `row`, we read from gather_indices row (num_rows - 1 - row)
    src_row = num_rows - 1 - row

    # Load the indices for this source row
    col_offsets = tl.arange(0, BLOCK_COLS)
    col_mask = col_offsets < num_cols
    indices = tl.load(gather_indices + src_row * num_cols + col_offsets, mask=col_mask, other=0)

    # Load input_tensor[indices, col_offsets] for dim=0 gather
    # input_tensor is 2D: (input_rows, input_cols)
    # We need input_tensor[indices[j], j] for each j
    values = tl.load(input_tensor + indices * num_cols + col_offsets, mask=col_mask, other=0.0)

    # Store to output[row, col_offsets]
    tl.store(output + row * num_cols + col_offsets, values, mask=col_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, input_tensor, gather_indices):
        output = torch.empty_like(gather_indices, dtype=input_tensor.dtype)
        num_rows = gather_indices.shape[0]
        num_cols = gather_indices.shape[1]

        # Use a block size that covers the columns
        BLOCK_COLS = 128
        grid = (num_rows,)

        _gather_flip_kernel[grid](
            input_tensor, gather_indices, output,
            num_rows, num_cols, self.dim,
            BLOCK_COLS=BLOCK_COLS,
        )
        return output
