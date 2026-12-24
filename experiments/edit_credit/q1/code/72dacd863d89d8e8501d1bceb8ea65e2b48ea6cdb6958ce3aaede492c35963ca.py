import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_softmax_kernel(x, out,
                            n_rows, n_cols,
                            BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    x_ptr = x + row * n_cols
    block_start = tl.arange(0, BLOCK_SIZE)
    mask = block_start < n_cols
    y = tl.load(x_ptr + block_start, mask=mask)
    s = tl.sigmoid(y)
    # softmax over dim=1
    s_max = tl.max(s, 0)
    exp_s = tl.exp(s - s_max)
    sum_exp = tl.sum(exp_s, 0)
    result = exp_s / sum_exp
    out_ptr = out + row * n_cols
    tl.store(out_ptr + block_start, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_rows, n_cols = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        _sigmoid_softmax_kernel[(n_rows,)](x, out, n_rows, n_cols, BLOCK_SIZE=BLOCK_SIZE)
        return out
