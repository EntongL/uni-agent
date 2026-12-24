import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_row_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK
    offs = cols + tl.arange(0, BLOCK)
    mask = offs < n_cols
    row_ptr = x_ptr + row * n_cols
    x = tl.load(row_ptr + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp_x = tl.exp(x - x_max)
    denom = tl.sum(exp_x, axis=0)
    result = exp_x / denom
    tl.store(out_ptr + row * n_cols + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.dim = input_shape

    def forward(self, x):
        out = torch.empty_like(x)
        n_cols = x.shape[self.dim]
        BLOCK = 128
        n_blocks = (n_cols + BLOCK - 1) // BLOCK
        grid = (x.shape[0], n_blocks)
        _softmax_row_kernel[grid](x, out, n_cols, BLOCK=BLOCK)
        return out
