import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_logical_and_kernel(X, Y, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # GELU (tanh approximation)
    x3 = x * x * x
    inner = 0.7978845608028654 * (x + 0.044715 * x3)
    gelu = 0.5 * x * (1.0 + tl.math.tanh(inner))
    y = tl.load(Y + offs, mask=mask)
    # logical_and on float tensors: element-wise (a != 0) and (b != 0)
    result = (gelu != 0) & (y != 0)
    tl.store(Out + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _gelu_logical_and_kernel[grid](x, y, out, n, BLOCK=block)
        return out
