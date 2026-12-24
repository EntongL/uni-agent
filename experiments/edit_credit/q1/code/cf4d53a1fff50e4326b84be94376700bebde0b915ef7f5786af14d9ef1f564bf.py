import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, Y, ROWS, COLS, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    x_ptr = X + row * COLS
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < COLS
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.where(mask, x, float('-inf'))
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    s = tl.sum(e, 0)
    y = e / s
    y_ptr = Y + row * COLS
    tl.store(y_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        ROWS = x.shape[0]
        COLS = x.shape[1]
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(COLS)
        _softmax_kernel[(ROWS,)](x, y, ROWS, COLS, BLOCK_SIZE=BLOCK_SIZE)
        return y
