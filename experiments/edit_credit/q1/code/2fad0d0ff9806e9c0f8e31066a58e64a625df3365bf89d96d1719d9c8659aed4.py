import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_cosine_kernel(X1, X2, OUT,
                       N, eps,
                       BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = row * N

    x1 = tl.load(X1 + base + offs, mask=mask, other=0.0)
    x2 = tl.load(X2 + base + offs, mask=mask, other=0.0)

    e1 = tl.erf(x1)

    dot = tl.sum(e1 * x2, axis=0)
    n1 = tl.sqrt(tl.sum(e1 * e1, axis=0) + eps)
    n2 = tl.sqrt(tl.sum(x2 * x2, axis=0) + eps)

    out = dot / (n1 * n2)
    tl.store(OUT + row, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        R, N = x1.shape
        out = torch.empty((R,), device=x1.device, dtype=x1.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _erf_cosine_kernel[(R,)](x1, x2, out, N, 1e-8, BLOCK_SIZE=BLOCK_SIZE)
        return out
