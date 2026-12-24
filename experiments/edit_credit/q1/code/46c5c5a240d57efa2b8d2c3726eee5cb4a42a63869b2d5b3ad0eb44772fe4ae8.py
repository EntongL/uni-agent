import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_and_kernel(X, Y, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    # GELU (tanh approximation)
    c = 0.7978845608028654
    sqrt2_over_pi = 0.7978845608028654
    inner = sqrt2_over_pi * (x + 0.044715 * x * x * x)
    t = tl.math.tanh(inner)
    gelu = 0.5 * x * (1.0 + t)
    res = (gelu != 0) & (y != 0)
    tl.store(Out + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _gelu_and_kernel[grid](x, y, out, n, BLOCK=block)
        return out
