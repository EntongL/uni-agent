import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_cosine_kernel(X1, X2, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x1 = tl.load(X1 + row * N + offs, mask=mask, other=0.0)
    x2 = tl.load(X2 + row * N + offs, mask=mask, other=0.0)
    a = tl.erf(x1)
    dot = tl.sum(a * x2)
    na = tl.sqrt(tl.sum(a * a))
    nb = tl.sqrt(tl.sum(x2 * x2))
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
        out = torch.empty(rows, device=x1.device, dtype=x1.dtype)
        _erf_cosine_kernel[(rows,)](x1, x2, out, cols, BLOCK=256)
        return out
