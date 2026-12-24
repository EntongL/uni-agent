import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(X, Y, N, clamp_val, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask, other=float('-inf'))
    x = tl.minimum(tl.maximum(x, -clamp_val), clamp_val)
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    denom = tl.sum(e, axis=0)
    y = e / denom
    tl.store(Y + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        assert self.softmax_dim == 1, "softmax over dim 1 supported"
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _clamp_softmax_kernel[(M,)](
            x, y, N, self.clamp_val, BLOCK_SIZE=BLOCK_SIZE
        )
        return y
