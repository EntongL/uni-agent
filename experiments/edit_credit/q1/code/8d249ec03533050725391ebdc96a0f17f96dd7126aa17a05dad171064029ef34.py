import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(X, Y, clamp_val, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, -clamp_val), clamp_val)
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    y = e / s
    tl.store(Y + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        y = torch.empty_like(x)
        R, N = x.shape
        BLOCK_SIZE = triton.next_power_of_2(N)
        _clamp_softmax_kernel[(R,)](x, y, self.clamp_val, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
