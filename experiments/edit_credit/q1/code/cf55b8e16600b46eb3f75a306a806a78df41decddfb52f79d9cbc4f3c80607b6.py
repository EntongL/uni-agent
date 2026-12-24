import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, Y, n_rows, stride_row, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = X + row * stride_row
    x = tl.load(base + offs, mask=mask, other=float('-inf'))
    x = x.to(tl.float32)
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    denom = tl.sum(e, 0)
    y = e / denom
    tl.store(Y + row * stride_row + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.size(self.input_shape)
        n_rows = x.numel() // N
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_kernel[(n_rows,)](x, out, n_rows, N, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
