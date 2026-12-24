import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float("-inf"))
    xmax = tl.max(x, axis=0)
    x = x - xmax
    exp = tl.exp(x)
    denom = tl.sum(exp, axis=0)
    y = exp / denom
    tl.store(Y + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        N = x.shape[self.input_shape]
        grid = (x.numel() // N,)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
