import torch
import triton
import triton.language as tl


@triton.jit
def _row_min_broadcast(x_ptr, out_ptr, n_rows, n_cols, BLOCK: tl.constexpr):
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
        x_c = x.contiguous()
        if self.dim == x_c.dim() - 1:
            n_rows = x_c.shape[0]
            n_cols = x_c.shape[1]
            block = triton.next_power_of_2(n_cols)
            _row_min_broadcast[(n_rows,)](x_c, out, n_rows, n_cols, BLOCK=block)
        else:
            # handle dim 0 by transposing
            xt = x_c.t().contiguous()
            n_rows = xt.shape[0]
            n_cols = xt.shape[1]
            block = triton.next_power_of_2(n_cols)
            _row_min_broadcast[(n_rows,)](xt, out.t(), n_rows, n_cols, BLOCK=block)
        return out