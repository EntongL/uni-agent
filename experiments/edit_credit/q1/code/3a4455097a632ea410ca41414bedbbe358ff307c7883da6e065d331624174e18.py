import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    # tanh(x) = 2*sigmoid(x) - 1 = 2/(1+exp(-x)) - 1
    sig = 1.0 / (1.0 + tl.exp(-x))
    xt = 2.0 * sig - 1.0
    m = tl.max(xt, 0)
    e = tl.exp(xt - m)
    s = tl.sum(e, 0)
    out = e / s
    tl.store(OUT + row * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        R, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _tanh_softmax_kernel[(R,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
