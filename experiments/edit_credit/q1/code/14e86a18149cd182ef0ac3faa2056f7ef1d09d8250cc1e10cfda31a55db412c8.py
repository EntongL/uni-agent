import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_softmax_kernel(x_ptr, out_ptr,
                            n_rows, n_cols,
                            BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    row_start = row * n_cols
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(x_ptr + row_start + cols, mask=mask)
    # sigmoid
    s = tl.sigmoid(x)
    # softmax over dim 1
    m = tl.max(s, 0)
    e = tl.exp(s - m)
    sum_e = tl.sum(e, 0)
    result = e / sum_e
    tl.store(out_ptr + row_start + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_rows, n_cols = x.shape
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        out = torch.empty_like(x)
        _sigmoid_softmax_kernel[(n_rows,)](x, out, n_rows, n_cols, BLOCK_SIZE=BLOCK_SIZE)
        return out
