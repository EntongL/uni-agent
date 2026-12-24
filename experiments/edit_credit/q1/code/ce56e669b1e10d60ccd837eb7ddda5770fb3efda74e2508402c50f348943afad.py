import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, OUT, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    x = tl.load(X + row * N + offs_n, mask=mask, other=float('-inf'))
    # tanh
    e = tl.exp(x)
    x = (e - tl.exp(-x)) / (e + tl.exp(-x))
    # softmax along dim 1
    m = tl.max(x, axis=0)
    e2 = tl.exp(x - m)
    denom = tl.sum(e2, axis=0)
    out = e2 / denom
    tl.store(OUT + row * N + offs_n, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _tanh_softmax_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
