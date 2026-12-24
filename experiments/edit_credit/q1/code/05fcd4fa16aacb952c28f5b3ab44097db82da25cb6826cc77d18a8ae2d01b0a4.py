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
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols
    x = tl.load(x_ptr + row_start + offs, mask=mask)
    # sigmoid
    s = tl.sigmoid(x)
    # softmax along dim=1
    m = tl.max(s, 0)
    exp_s = tl.exp(s - m)
    denom = tl.sum(exp_s, 0)
    result = exp_s / denom
    tl.store(out_ptr + row_start + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_rows, n_cols = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        _sigmoid_softmax_kernel[(n_rows,)](x, out, n_rows, n_cols,
                                           BLOCK_SIZE=BLOCK_SIZE)
        return out
