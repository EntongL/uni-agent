import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_prod_kernel(X, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    vals = tl.load(X + row * N + cols, mask=mask, other=1.0)
    vals = tl.ceil(vals)
    result = tl.prod(vals, axis=0)
    tl.store(Out + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        n_rows = shape[0]
        n_cols = shape[1]
        out = torch.empty((n_rows, 1), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(n_cols)
        _ceil_prod_kernel[(n_rows,)](x, out, n_cols, BLOCK=BLOCK)
        return out
