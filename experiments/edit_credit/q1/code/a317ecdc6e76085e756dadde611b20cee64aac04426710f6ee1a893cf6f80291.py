import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stage1_tanh(X, T, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask, other=0.0)
    t = tl.math.tanh(x)
    tl.store(T + base + offs, t, mask=mask)


@triton.jit
def _stage2_softmax(T, Y, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    t = tl.load(T + base + offs, mask=mask, other=float("-inf"))
    tmax = tl.max(t, axis=0)
    e = tl.exp(t - tmax)
    denom = tl.sum(e, axis=0)
    y = e / denom
    tl.store(Y + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        BLOCK_SIZE = triton.next_power_of_2(N)
        t = torch.empty((M, N), dtype=x.dtype, device=x.device)
        y = torch.empty((M, N), dtype=x.dtype, device=x.device)
        _stage1_tanh[(M,)](x, t, N, BLOCK_SIZE=BLOCK_SIZE)
        _stage2_softmax[(M,)](t, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
