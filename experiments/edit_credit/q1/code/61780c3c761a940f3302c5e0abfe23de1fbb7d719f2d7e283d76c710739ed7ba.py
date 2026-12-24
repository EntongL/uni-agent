import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_relu_kernel(X1, X2, Out,
                        M, N,
                        BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x1 = tl.load(X1 + row * N + offs, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(X2 + row * N + offs, mask=mask, other=0.0).to(tl.float32)

    dot = tl.sum(x1 * x2)
    n1 = tl.sqrt(tl.sum(x1 * x1))
    n2 = tl.sqrt(tl.sum(x2 * x2))

    denom = n1 * n2
    sim = tl.where(denom > 0, dot / tl.where(denom > 0, denom, 1.0), 0.0)
    sim = tl.maximum(sim, 0.0)

    tl.store(Out + row, sim)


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

        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)

        BLOCK_SIZE = _next_pow2(N)
        _cosine_relu_kernel[(M,)](x1, x2, out, M, N, BLOCK_SIZE=BLOCK_SIZE)

        return out
