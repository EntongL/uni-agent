import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_prod_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    vals = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0)
    vals = tl.math.ceil(vals)
    result = tl.prod(vals, axis=0)
    tl.store(out_ptr + row, result)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        n_rows = shape[0]
        n_cols = shape[1]
        out = torch.empty((n_rows, 1), device=x.device, dtype=x.dtype)
        BLOCK = _next_pow2(n_cols)
        _ceil_prod_kernel[(n_rows,)](x, out, n_cols, BLOCK=BLOCK)
        return out
