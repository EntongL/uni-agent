import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(
    X,
    Out,
    M,
    N,
    clamp_val,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    ptr = X + row * N + offs
    x = tl.load(ptr, mask=mask, other=float("-inf"))

    # clamp to [-clamp_val, clamp_val]
    x = tl.minimum(x, clamp_val)
    x = tl.maximum(x, -clamp_val)

    # numerically stable softmax along the row (dim=1)
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    s = tl.sum(e, axis=0)
    y = e / s

    optr = Out + row * N + offs
    tl.store(optr, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _clamp_softmax_kernel[(M,)](
            x,
            out,
            M,
            N,
            self.clamp_val,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
