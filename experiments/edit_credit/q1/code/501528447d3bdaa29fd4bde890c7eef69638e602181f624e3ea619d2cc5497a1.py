import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(X, Y, M, N, clamp_val, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=float("-inf"))
    x = tl.clamp(x, -clamp_val, clamp_val)
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    y = e / s
    tl.store(Y + row * N + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        if x.dim() == 2:
            M, N = x.shape
        else:
            M = x.numel() // x.shape[-1]
            N = x.shape[-1]
        BLOCK_N = triton.next_power_of_2(N)
        _clamp_softmax_kernel[(M,)](x, y, M, N, self.clamp_val, BLOCK_N=BLOCK_N)
        return y
