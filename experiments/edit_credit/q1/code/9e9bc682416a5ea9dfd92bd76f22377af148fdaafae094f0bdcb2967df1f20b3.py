import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clone_softmax_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    exp_sum = tl.sum(exp, axis=0)
    y = exp / exp_sum
    tl.store(out_ptr + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[self.input_shape]
        BLOCK_N = triton.next_power_of_2(N)
        _clone_softmax_kernel[(x.shape[0],)](x, out, N, BLOCK_N=BLOCK_N)
        return out
