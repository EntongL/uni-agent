import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0.0)
    # tanh
    t = tl.math.tanh(x)
    # softmax along columns
    t_max = tl.max(t, axis=0)
    exp = tl.exp(t - t_max)
    exp = tl.where(mask, exp, 0.0)
    result = exp / tl.sum(exp, axis=0)
    tl.store(out_ptr + row * n_cols + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_rows, n_cols = x.shape
        BLOCK = triton.next_power_of_2(n_cols)
        _tanh_softmax_kernel[(n_rows,)](x, out, n_cols, BLOCK=BLOCK)
        return out
