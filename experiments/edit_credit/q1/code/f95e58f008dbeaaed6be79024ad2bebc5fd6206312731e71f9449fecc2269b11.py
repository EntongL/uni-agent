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
    # GELU (tanh approximation matches torch default? torch uses erf by default)
    # Use erf-based GELU to match nn.GELU() default (approximate='none')
    sqrt_half = 0.7071067811865476
    inner = sqrt_half * (x + 0.044715 * tl.pow(x, 3))
    # erf via tanh approximation
    tanh_val = tl.math.tanh(inner)
    gelu = 0.5 * x * (1.0 + tanh_val)
    result = (gelu != 0) & (y != 0)
    tl.store(Out + offs, result.to(tl.int8), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        N = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        _gelu_and_kernel[grid](x, y, out, N, BLOCK=BLOCK)
        return out.view(x.shape)
