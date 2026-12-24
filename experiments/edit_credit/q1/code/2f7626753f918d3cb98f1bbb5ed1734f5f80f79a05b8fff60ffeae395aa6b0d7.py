import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_prod_kernel(x, out, ROWS, COLS, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x + row * COLS
    # load row
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < COLS
    x_row = tl.load(base + offs, mask=mask)
    # softmax
    x_max = tl.max(x_row, 0)
    exp = tl.exp(x_row - x_max)
    sum_exp = tl.sum(exp, 0)
    # softmax values = exp / sum_exp
    # prod of softmax values = prod(exp) / (sum_exp ** COLS)
    prod_exp = tl.prod(exp, 0)
    result = prod_exp / tl.exp(COLS * tl.log(sum_exp))
    # equivalent to prod_exp / (sum_exp ** COLS)
    tl.store(out + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        ROWS, COLS = x.shape
        out = torch.empty(ROWS, device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(COLS)
        _softmax_prod_kernel[(ROWS,)](x, out, ROWS, COLS, BLOCK_SIZE=BLOCK_SIZE)
        return out
