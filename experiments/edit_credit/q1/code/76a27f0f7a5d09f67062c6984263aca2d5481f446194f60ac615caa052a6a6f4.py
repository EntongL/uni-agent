import torch
import triton
import triton.language as tl


@triton.jit
def _sort_amin_min_kernel(x_ptr, out_ptr, n_rows, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * n_cols
    vals = tl.load(x_ptr + base + tl.arange(0, BLOCK))
    mn = tl.min(vals)
    tl.store(out_ptr + base + tl.arange(0, BLOCK), mn)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        rows, cols = x.shape
        block = triton.next_power_of_2(cols)
        _sort_amin_min_kernel[(rows,)](x, out, rows, cols, BLOCK=block)
        return out
