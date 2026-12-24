import torch
import triton
import triton.language as tl


@triton.jit
def _tril_sign_kernel(x_ptr, out_ptr, batch, size):
    b = tl.program_id(0)
    # each program handles one batch element of size x size
    rows = tl.program_id(1)
    offs_row = rows * 8 + tl.arange(0, 8)
    offs_col = tl.arange(0, 8)
    mask = (offs_row < size) & (offs_col < size)
    ptr = x_ptr + b * size * size + offs_row[:, None] * size + offs_col[None, :]
    x = tl.load(ptr, mask=mask, other=0.0)
    # tril: keep where row >= col
    tril_mask = offs_row[:, None] >= offs_col[None, :]
    result = tl.where(tril_mask & mask, x, 0.0)
    # sign
    result = tl.where(result > 0, 1.0, tl.where(result < 0, -1.0, 0.0))
    out_ptr + b * size * size + offs_row[:, None] * size + offs_col[None, :]
    tl.store(out_ptr + b * size * size + offs_row[:, None] * size + offs_col[None, :], result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        batch = x.shape[0]
        size = x.shape[1]
        # number of row tiles per batch element
        num_row_tiles = (size + 7) // 8
        grid = (batch, num_row_tiles)
        _tril_sign_kernel[grid](x, out, batch, size)
        return out
