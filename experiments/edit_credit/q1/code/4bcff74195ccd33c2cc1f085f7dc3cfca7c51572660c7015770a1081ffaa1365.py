import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _deg2rad_relu_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    result = tl.maximum(x * (3.141592653589793 / 180.0), 0.0)
    tl.store(Out + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK_SIZE = triton.next_power_of_2(numel)
        _deg2rad_relu_kernel[(1,)](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
