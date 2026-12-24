import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(x_ptr, out_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols
    base = x_ptr + row * n_cols
    x = tl.load(base + offs, mask=mask, other=float("-inf"))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    s = tl.sum(e, axis=0)
    out = e / s
    tl.store(out_ptr + row * n_cols + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x2 = x.reshape(x.shape[0], x.shape[1])
        out = torch.empty_like(x2)
        n_rows = x2.shape[0]
        n_cols = x2.shape[1]
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        _softmax_kernel[(n_rows,)](x2, out, n_rows, n_cols, BLOCK_SIZE=BLOCK_SIZE)
        return out
