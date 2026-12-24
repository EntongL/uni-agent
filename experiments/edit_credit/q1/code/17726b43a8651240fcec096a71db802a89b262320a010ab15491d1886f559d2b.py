import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_relu_kernel(X1, X2, Out,
                        M, N,
                        BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    base = row * N + offs
    x1 = tl.load(X1 + base, mask=mask, other=0.0)
    x2 = tl.load(X2 + base, mask=mask, other=0.0)

    dot = tl.sum(x1 * x2)
    n1 = tl.sqrt(tl.sum(x1 * x1))
    n2 = tl.sqrt(tl.sum(x2 * x2))

    denom = n1 * n2
    denom = tl.where(denom == 0.0, 1.0, denom)
    sim = dot / denom
    val = tl.maximum(sim, 0.0)
    tl.store(Out + row, val)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M, N = x1.shape
        out = torch.empty((M,), dtype=x1.dtype, device=x1.device)
        BLOCK_N = _next_pow2(N)
        _cosine_relu_kernel[(M,)](x1, x2, out, M, N, BLOCK_N=BLOCK_N)
        return out
