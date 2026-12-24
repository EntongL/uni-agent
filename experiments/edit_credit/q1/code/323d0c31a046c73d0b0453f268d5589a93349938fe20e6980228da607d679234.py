import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_row_kernel(X, Out, ROWS, COLS, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * COLS
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < COLS
    x = tl.load(base + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, 0)
    e = tl.exp(x - x_max)
    denom = tl.sum(e, 0)
    out_row = Out + row * COLS
    tl.store(out_row + offs, e / denom, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.detach(x)
        x = x.contiguous()
        ROWS, COLS = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(COLS)
        _softmax_row_kernel[(ROWS,)](x, out, ROWS, COLS, BLOCK_SIZE=BLOCK_SIZE)
        return out
