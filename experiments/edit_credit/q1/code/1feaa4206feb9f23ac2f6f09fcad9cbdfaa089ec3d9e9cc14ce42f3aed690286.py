import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_prod_kernel(x, out,
                         ROWS, COLS,
                         BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x + row * COLS
    # load the row
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < COLS
    x_row = tl.load(base + offs, mask=mask)
    # softmax
    x_max = tl.max(x_row, 0)
    exp_x = tl.exp(x_row - x_max)
    sum_exp = tl.sum(exp_x, 0)
    softmax_x = exp_x / sum_exp
    # prod over the row
    prod_val = tl.prod(softmax_x, 0)
    tl.store(out + row, prod_val)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        ROWS = x.shape[0]
        COLS = x.shape[1]
        out = torch.empty(ROWS, device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(COLS)
        _softmax_prod_kernel[(ROWS,)](x, out, ROWS, COLS, BLOCK_SIZE=BLOCK_SIZE)
        return out
