import torch
import torch.nn as nn
import triton
import triton.language as tl


def _pow2_ge(n: int) -> int:
    p = 1
    while p < n:
        p = p * 2
    return p


def _div_up(a: int, b: int) -> int:
    return (a + b - 1) // b


@triton.jit
def _softmax_exp_kernel(X, Out,
                        M, N,
                        BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + pid * N + offs, mask=mask, other=float("-inf"))
    neg = -x
    m = -tl.min(neg, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    p = e / s
    out = tl.exp(p)
    tl.store(Out + pid * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = _pow2_ge(N)
        grid = (_div_up(M, 1),)
        _softmax_exp_kernel[grid](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
