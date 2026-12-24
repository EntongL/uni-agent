import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_cosine_kernel(X1, X2, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x1 = tl.load(X1 + row * N + offs, mask=mask, other=0.0)
    x2 = tl.load(X2 + row * N + offs, mask=mask, other=0.0)
    e = tl.erf(x1)
    dot = tl.sum(e * x2, axis=0)
    norm1 = tl.sqrt(tl.sum(e * e, axis=0))
    norm2 = tl.sqrt(tl.sum(x2 * x2, axis=0))
    denom = norm1 * norm2
    denom = tl.where(denom == 0.0, 1.0, denom)
    out = dot / denom
    tl.store(OUT + row, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        N = x1.shape[-1]
        out = torch.empty(x1.shape[:-1], dtype=x1.dtype, device=x1.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _erf_cosine_kernel[(x1.numel() // N,)](x1, x2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
