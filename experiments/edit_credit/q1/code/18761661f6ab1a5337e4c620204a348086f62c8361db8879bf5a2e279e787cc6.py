import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_relu_kernel(X1, X2, OUT, D, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    x1_base = X1 + row * D
    x2_base = X2 + row * D
    x1 = tl.load(x1_base + offs).to(tl.float32)
    x2 = tl.load(x2_base + offs).to(tl.float32)
    dot = tl.sum(x1 * x2)
    n1 = tl.sqrt(tl.sum(x1 * x1))
    n2 = tl.sqrt(tl.sum(x2 * x2))
    denom = n1 * n2
    cos = dot / denom
    relu = tl.maximum(cos, 0.0)
    OUT += row
    tl.store(OUT, relu.to(OUT.dtype.element_ty))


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
        N, D = x1.shape
        out = torch.empty((N,), device=x1.device, dtype=x1.dtype)
        BLOCK_SIZE = _next_pow2(D)
        _cosine_relu_kernel[(N,)](x1, x2, out, D, BLOCK_SIZE=BLOCK_SIZE)
        return out
