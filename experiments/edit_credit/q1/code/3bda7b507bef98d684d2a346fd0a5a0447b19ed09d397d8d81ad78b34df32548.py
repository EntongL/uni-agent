import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_kernel(X, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0)
    tl.store(Out + row * N + offs, tl.erf(x), mask=mask)


@triton.jit
def _cosine_kernel(A, B, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(A + row * N + offs, mask=mask, other=0.0)
    b = tl.load(B + row * N + offs, mask=mask, other=0.0)
    dot = tl.sum(a * b)
    na = tl.sqrt(tl.sum(a * a))
    nb = tl.sqrt(tl.sum(b * b))
    denom = na * nb
    result = tl.where(denom == 0, 0.0, dot / denom)
    tl.store(Out + row, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        rows, cols = x1.shape
        erf_out = torch.empty_like(x1)
        _erf_kernel[(rows,)](x1, erf_out, cols, BLOCK=cols)
        out = torch.empty(rows, device=x1.device, dtype=x1.dtype)
        _cosine_kernel[(rows,)](erf_out, x2, out, cols, BLOCK=cols)
        return out
