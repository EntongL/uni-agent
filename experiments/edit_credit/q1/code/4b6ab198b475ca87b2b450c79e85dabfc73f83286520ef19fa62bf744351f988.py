import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_prod_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    vals = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=1.0)
    vals = tl.ceil(vals)
    result = tl.prod(vals, axis=0)
    tl.store(out_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        n_rows, n_cols = x.shape
        out = torch.empty((n_rows, 1), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(n_cols)
        _ceil_prod_kernel[(n_rows,)](x, out, n_cols, BLOCK=BLOCK)
        return out
