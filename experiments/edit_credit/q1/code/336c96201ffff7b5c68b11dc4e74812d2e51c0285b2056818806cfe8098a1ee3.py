import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_row_kernel(X, Y, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    x_base = X + row * N
    y_base = Y + row * N

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(x_base + offs, mask=mask, other=float('-inf'))

    x_max = tl.max(x, axis=0)
    # Guard against a row that is all -inf (cannot happen for real inputs)
    x_max = tl.where(tl.isinf(x_max), 0.0, x_max)

    e = tl.exp(x - x_max)
    denom = tl.sum(e, axis=0)
    y = e / denom

    tl.store(y_base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        N = x.shape[-1]
        M = x.numel() // N
        x = x.contiguous()
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_row_kernel[(M,)](x, y, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
