import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_sigmoid_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # GELU (tanh approximation, matches nn.GELU() default)
    inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    gelu = 0.5 * x * (1.0 + tl.math.tanh(inner))
    # sigmoid
    y = tl.sigmoid(gelu)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _gelu_sigmoid_kernel[grid](x, out, n, BLOCK=block)
        return out
