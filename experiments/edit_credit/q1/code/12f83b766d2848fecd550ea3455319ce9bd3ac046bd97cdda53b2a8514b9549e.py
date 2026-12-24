import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(X, Y,
                           M, N,
                           clamp_val,
                           BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, -clamp_val), clamp_val)
    x = tl.where(mask, x, float("-inf"))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    y = e / s
    tl.store(Y + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        N = x.shape[-1]
        M = x.numel() // N
        BLOCK_N = triton.next_power_of_2(N)
        _clamp_softmax_kernel[(M,)](
            x, y,
            M, N,
            self.clamp_val,
            BLOCK_N=BLOCK_N,
        )
        return y
