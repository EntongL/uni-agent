import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=0.0)
    # tanh
    t = tl.math.tanh(x)
    # softmax over dim 1
    t_max = tl.max(t, axis=0)
    exp = tl.exp(t - t_max)
    exp = tl.where(mask, exp, 0.0)
    total = tl.sum(exp, axis=0)
    result = exp / total
    tl.store(Out + row * N + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        rows, cols = x.shape
        BLOCK_N = triton.next_power_of_2(cols)
        _tanh_softmax_kernel[(rows,)](x, out, cols, BLOCK_N=BLOCK_N)
        return out
