import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_row_kernel(x_ptr, out_ptr, row_len, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * row_len
    offs = tl.arange(0, BLOCK)
    mask = offs < row_len
    x = tl.load(base + offs, mask=mask, other=float('-inf'))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    y = e / tl.sum(e, axis=0)
    tl.store(out_ptr + row * row_len + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty_like(x)
        row = x.shape[self.input_shape]
        grid = (x.numel() // row,)
        _softmax_row_kernel[grid](x, out, row, BLOCK=row)
        return out
