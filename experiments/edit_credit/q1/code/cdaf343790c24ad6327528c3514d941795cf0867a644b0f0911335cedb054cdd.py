import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    x = x - x_max
    exp_x = tl.exp(x)
    sum_exp = tl.sum(exp_x, axis=0)
    y = exp_x / sum_exp
    tl.store(Y + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty_like(x)
        dim = self.input_shape
        ndim = x.dim()
        if dim < 0:
            dim += ndim
        if dim == ndim - 1:
            N = x.shape[dim]
            M = x.numel() // N
            grid = (M,)
        else:
            # General non-last dim: treat each row as the contiguous dim slice
            N = x.shape[dim]
            M = x.numel() // N
            grid = (M,)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
