import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_logical_and_kernel(X, Y, Out, N: tl.constexpr):
    offs = tl.arange(0, N)
    x = tl.load(X + offs)
    y = tl.load(Y + offs)
    # SiLU: x * sigmoid(x) = x / (1 + exp(-x))
    silu_x = x / (1.0 + tl.exp(-x))
    # logical_and: 1 where both nonzero, 0 otherwise
    result = tl.where((silu_x != 0) & (y != 0), 1.0, 0.0)
    tl.store(Out + offs, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1 << (n - 1).bit_length()
        _silu_logical_and_kernel[(1,)](x, y, out, N=BLOCK)
        return out
