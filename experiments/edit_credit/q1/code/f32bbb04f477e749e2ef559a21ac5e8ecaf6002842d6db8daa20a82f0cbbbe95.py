import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(x_ptr, out_ptr, num_cols, BLOCK_COLS: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_COLS)
    mask = cols < num_cols
    x = tl.load(x_ptr + row * num_cols + cols, mask=mask, other=-float('inf'))
    x_max = tl.max(x, axis=0)
    exp_x = tl.exp(x - x_max)
    softmax = exp_x / tl.sum(exp_x, axis=0)
    result = tl.exp(softmax)
    tl.store(out_ptr + row * num_cols + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        num_rows, num_cols = x.shape
        BLOCK_COLS = triton.next_power_of_2(num_cols)
        _softmax_exp_kernel[(num_rows,)](x, out, num_cols, BLOCK_COLS=BLOCK_COLS)
        return out
