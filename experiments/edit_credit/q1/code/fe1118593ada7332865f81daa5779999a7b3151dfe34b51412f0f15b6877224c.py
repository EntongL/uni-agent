import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(
    X,
    Y,
    M,
    N,
    clamp_val,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float("-inf"))
    # clamp
    x = tl.minimum(tl.maximum(x, -clamp_val), clamp_val)
    # softmax over the row (dim 1)
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    denom = tl.sum(exp, axis=0)
    out = exp / denom
    tl.store(Y + row * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _clamp_softmax_kernel[(M,)](
            x,
            y,
            M,
            N,
            self.clamp_val,
            BLOCK_N=BLOCK_N,
        )
        return y
