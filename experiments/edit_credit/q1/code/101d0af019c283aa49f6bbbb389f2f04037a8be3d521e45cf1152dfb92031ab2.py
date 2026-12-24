import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_dim1_kernel(X, Y, n_rows, COLS, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * COLS
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < COLS
    xptr = X + base + offs
    x = tl.load(xptr, mask=mask)
    x = tl.where(mask, x, float('-inf'))
    xmax = tl.max(x, 0)
    e = tl.exp(x - xmax)
    # zero out masked lanes before sum
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, 0)
    res = e / s
    res = tl.where(mask, res, 0.0)
    tl.store(Y + base + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_rows, cols = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(cols)
        _softmax_dim1_kernel[(n_rows,)](x, y, n_rows, cols, BLOCK_SIZE=BLOCK_SIZE)
        return y
