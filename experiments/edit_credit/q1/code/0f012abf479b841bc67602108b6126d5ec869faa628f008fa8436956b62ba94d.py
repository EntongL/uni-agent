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
    # tanh(x) = 2 * sigmoid(2x) - 1
    t = 2.0 * tl.sigmoid(2.0 * x) - 1.0
    # softmax along columns
    t = tl.where(mask, t, float('-inf'))
    t_exp = tl.exp(t - tl.max(t, axis=0))
    out = t_exp / tl.sum(t_exp, axis=0)
    tl.store(out_ptr + row * n_cols + cols, out, mask=mask)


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
