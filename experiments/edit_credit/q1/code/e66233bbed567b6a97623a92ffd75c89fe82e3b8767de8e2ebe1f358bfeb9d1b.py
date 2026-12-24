import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_relu_kernel(X1, X2, OUT, D, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D
    base1 = X1 + row * D
    base2 = X2 + row * D
    x1 = tl.load(base1 + offs, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(base2 + offs, mask=mask, other=0.0).to(tl.float32)
    dot = tl.sum(x1 * x2)
    n1 = tl.sqrt(tl.sum(x1 * x1))
    n2 = tl.sqrt(tl.sum(x2 * x2))
    denom = n1 * n2
    sim = dot / denom
    res = tl.maximum(sim, 0.0)
    tl.store(OUT + row, res)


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
        M, D = x1.shape
        out = torch.empty((M,), device=x1.device, dtype=torch.float32)
        BLOCK_SIZE = _next_pow2(D)
        _cosine_relu_kernel[(M,)](x1, x2, out, D, BLOCK_SIZE=BLOCK_SIZE)
        return out.to(x1.dtype)
