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
    # tanh(x) = 2 * sigmoid(2x) - 1
    t = 2.0 * tl.sigmoid(2.0 * x) - 1.0
    t = tl.where(mask, t, -float('inf'))
    # softmax over dim 1
    t = t - tl.max(t, axis=0)
    e = tl.exp(t)
    e = e / tl.sum(e, axis=0)
    tl.store(Out + row * N + cols, e, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        rows, n = x.shape
        BLOCK_N = triton.next_power_of_2(n)
        _tanh_softmax_kernel[(rows,)](x, out, n, BLOCK_N=BLOCK_N)
        return out
