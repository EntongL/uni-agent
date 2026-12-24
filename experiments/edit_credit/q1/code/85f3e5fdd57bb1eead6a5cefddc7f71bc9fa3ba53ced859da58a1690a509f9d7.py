import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_relu_kernel(x1_ptr, x2_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base1 = x1_ptr + row * N + offs
    base2 = x2_ptr + row * N + offs
    a = tl.load(base1, mask=mask, other=0.0)
    b = tl.load(base2, mask=mask, other=0.0)
    a = a.to(tl.float32)
    b = b.to(tl.float32)
    dot = tl.sum(a * b)
    na = tl.sqrt(tl.sum(a * a))
    nb = tl.sqrt(tl.sum(b * b))
    denom = na * nb
    denom = tl.where(denom == 0.0, 1.0, denom)
    sim = dot / denom
    sim = tl.maximum(sim, 0.0)
    tl.store(out_ptr + row, sim.to(out_ptr.dtype.element_ty))


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        M, N = x1.shape
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        BLOCK_SIZE = _next_pow2(N)
        _cosine_relu_kernel[(M,)](x1, x2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
