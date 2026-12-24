import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_logical_or_kernel(x_ptr, out_ptr,
                               num_rows, num_cols):
    row = tl.program_id(0)
    base = x_ptr + row * num_cols
    offs = tl.arange(0, num_cols)
    mask = offs < num_cols
    x = tl.load(base + offs, mask=mask)
    # softmax over columns
    x_max = tl.max(x, axis=0)
    exp_x = tl.exp(x - x_max)
    sum_exp = tl.sum(exp_x, axis=0)
    softmax = exp_x / sum_exp
    # extract column 0 and column 1
    # softmax is a vector of size num_cols; we need element 0 and element 1
    # use sum with masks to pick specific elements
    col0_mask = (offs == 0)
    col1_mask = (offs == 1)
    s0 = tl.sum(tl.where(col0_mask, softmax, 0), axis=0)
    s1 = tl.sum(tl.where(col1_mask, softmax, 0), axis=0)
    result = (s0 > 0.5) | (s1 > 0.5)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        num_rows = x.shape[0]
        num_cols = x.shape[1]
        out = torch.empty(num_rows, dtype=torch.bool, device=x.device)
        _softmax_logical_or_kernel[(num_rows,)](x, out, num_rows, num_cols)
        return out
