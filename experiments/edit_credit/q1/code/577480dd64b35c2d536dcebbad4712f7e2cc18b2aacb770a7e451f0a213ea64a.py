import torch
import triton
import triton.language as tl


@triton.jit
def _logical_not_tril_kernel(x_ptr, out_ptr, n_rows, n_cols, diagonal, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col_start = tl.program_id(1) * BLOCK
    cols = col_start + tl.arange(0, BLOCK)
    col_mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=col_mask, other=0)
    result = (x == 0)
    keep = (row - cols) >= diagonal
    result = tl.where(keep & col_mask, result, 0)
    tl.store(out_ptr + row * n_cols + cols, result, mask=col_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim

    def forward(self, x):
        out = torch.empty_like(x)
        n_rows, n_cols = x.shape
        grid = (n_rows, triton.cdiv(n_cols, 128))
        _logical_not_tril_kernel[grid](x, out, n_rows, n_cols, self.input_dim, BLOCK=128)
        return out
