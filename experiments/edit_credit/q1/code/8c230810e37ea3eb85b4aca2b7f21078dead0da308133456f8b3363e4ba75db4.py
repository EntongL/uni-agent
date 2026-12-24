import torch
import triton
import triton.language as tl


@triton.jit
def _abs_prod_kernel(X, Out, NROWS, NCOLS, BLOCK: tl.constexpr):
    col = tl.program_id(0)
    rows = tl.arange(0, BLOCK)
    mask = rows < NROWS
    vals = tl.load(X + rows * NCOLS + col, mask=mask, other=1.0)
    vals = tl.abs(vals)
    result = tl.exp(tl.sum(tl.log(vals)))
    tl.store(Out + col, result)


class ModelNew(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.shape = shape

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        out = torch.empty(cols, dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(rows)
        _abs_prod_kernel[(cols,)](x, out, rows, cols, BLOCK=BLOCK)
        return out
