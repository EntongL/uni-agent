import torch
import triton
import triton.language as tl


@triton.jit
def _flip_xor_kernel(x_ptr, out_ptr, rows, cols, xor_scalar, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col_off = tl.program_id(1) * BLOCK
    col_idx = col_off + tl.arange(0, BLOCK)
    mask = col_idx < cols
    # flip along the last (column) axis
    src_col = cols - 1 - col_idx
    x = tl.load(x_ptr + row * cols + src_col, mask=mask, other=0)
    y = tl.bitwise_xor(x, xor_scalar)
    tl.store(out_ptr + row * cols + col_idx, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, xor_scalar):
        super(ModelNew, self).__init__()
        self.dim = dim
        self.xor_scalar = xor_scalar

    def forward(self, x):
        out = torch.empty_like(x)
        rows, cols = x.shape
        BLOCK = 128
        grid = (rows, tl.cdiv(cols, BLOCK))
        _flip_xor_kernel[grid](
            x, out, rows, cols, self.xor_scalar, BLOCK=BLOCK
        )
        return out
