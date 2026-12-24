import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_relu_kernel(X1, X2, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base1 = X1 + row * N
    base2 = X2 + row * N
    a = tl.load(base1 + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(base2 + offs, mask=mask, other=0.0).to(tl.float32)
    dot = tl.sum(a * b)
    na = tl.sqrt(tl.sum(a * a))
    nb = tl.sqrt(tl.sum(b * b))
    denom = na * nb
    denom = tl.where(denom > 0.0, denom, 1.0)
    sim = dot / denom
    out = tl.maximum(sim, 0.0)
    tl.store(OUT + row, out)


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
        B, N = x1.shape
        out = torch.empty((B,), device=x1.device, dtype=torch.float32)
        BLOCK_SIZE = _next_pow2(N)
        _cosine_relu_kernel[(B,)](x1, x2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    x1 = torch.randn(32, 128)
    x2 = torch.randn(32, 128)
    return [x1, x2]


def get_init_inputs():
    return []
