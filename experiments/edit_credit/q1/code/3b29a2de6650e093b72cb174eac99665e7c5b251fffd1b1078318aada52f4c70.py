import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_logical_or_kernel(x_ptr, out_ptr,
                               input_dim1, input_dim2, total_per_row,
                               BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    pid1 = tl.program_id(1)
    col = pid1 * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col_mask = col < (input_dim2 - input_dim1)
    off = row * total_per_row + col
    a = tl.load(x_ptr + off, mask=col_mask, other=0.0)
    b = tl.load(x_ptr + off + input_dim1, mask=col_mask, other=0.0)
    r = (a != 0) | (b != 0)
    tl.store(out_ptr + row * (input_dim2 - input_dim1) + col, r, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self, flattened_size, input_dim1, input_dim2):
        super().__init__()
        self.input_dim1 = input_dim1
        self.input_dim2 = input_dim2

    def forward(self, x):
        B = x.shape[0]
        x2d = x.reshape(B, -1)
        dim1 = self.input_dim1
        dim2 = self.input_dim2
        out_cols = dim2 - dim1
        out = torch.empty((B, out_cols), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 32
        grid = (B, triton.cdiv(out_cols, BLOCK_SIZE))
        _flatten_logical_or_kernel[grid](
            x2d, out,
            dim1, dim2, x2d.shape[1],
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
