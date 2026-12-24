import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(X, Y, M, N, BLOCK_N: tl.constexpr, CLAMP_VAL: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float("-inf"))
    x = tl.minimum(tl.maximum(x, -CLAMP_VAL), CLAMP_VAL)
    x = tl.where(mask, x, float("-inf"))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    denom = tl.sum(e, axis=0)
    y = e / denom
    tl.store(Y + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        if self.softmax_dim == 1:
            M, N = x.shape
        else:
            N, M = x.shape
        BLOCK_N = triton.next_power_of_2(N)
        _clamp_softmax_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N,
                                    CLAMP_VAL=self.clamp_val)
        return out
