import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(X, Out,
                        M, N,
                        BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    xrow = X + row * N
    orow = Out + row * N

    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    x = tl.load(xrow + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, 0)

    e = tl.exp(x - m)
    s = tl.sum(e, 0)
    sm = e / s

    # exp(softmax(x)) = exp(x) * exp(-m)
    r = tl.exp(x) * tl.exp(-m)

    tl.store(orow + offs, r, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = _next_pow2(N)
        _softmax_exp_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
