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
    # GELU (erf form)
    gelu_x = 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))
    result = (gelu_x != 0) & (y != 0)
    tl.store(Out + offs, result.to(Out.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = x.numel()
        block = 1024
        grid = ((n + block - 1) // block,)
        _gelu_and_kernel[grid](x, y, out, n, BLOCK=block)
        return out
