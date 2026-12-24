import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(X, Y, M, N, CLAMP_VAL, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    x_ptr = X + row * N
    y_ptr = Y + row * N

    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, -CLAMP_VAL), CLAMP_VAL)

    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    s = tl.sum(e, axis=0)
    y = e / s
    tl.store(y_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _clamp_softmax_kernel[(M,)](x, out, M, N, self.clamp_val, BLOCK_N=BLOCK_N)
        return out
