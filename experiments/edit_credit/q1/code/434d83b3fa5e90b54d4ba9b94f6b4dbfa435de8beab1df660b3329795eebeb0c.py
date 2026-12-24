import torch
import triton
import triton.language as tl


@triton.jit
def _abs_prod_kernel(X, Out, NCOLS, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < NCOLS
    vals = tl.load(X + row * NCOLS + cols, mask=mask, other=1.0)
    vals = tl.abs(vals)
    result = tl.exp(tl.sum(tl.log(vals)))
    tl.store(Out + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.shape = shape

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        out = torch.empty(rows, dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(cols)
        _abs_prod_kernel[(rows,)](x, out, cols, BLOCK=BLOCK)
        return out
