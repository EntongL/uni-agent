import torch
import triton
import triton.language as tl


@triton.jit
def _amin_minimum_kernel(x_ptr, out_ptr, dim, ROWS, COLS, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    # load the row
    offs = tl.arange(0, BLOCK)
    mask = offs < COLS
    vals = tl.load(x_ptr + row * COLS + offs, mask=mask, other=float('inf'))
    row_min = tl.min(vals)
    result = tl.minimum(vals, row_min)
    tl.store(out_ptr + row * COLS + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        rows, cols = x.shape
        block_size = triton.next_power_of_2(cols)
        _amin_minimum_kernel[(rows,)](x, out, self.dim, rows, cols, BLOCK=block_size)
        return out
