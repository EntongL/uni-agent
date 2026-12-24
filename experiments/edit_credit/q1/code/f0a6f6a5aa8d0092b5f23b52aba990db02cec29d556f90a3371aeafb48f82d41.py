import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_std_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)
    mean = tl.sum(x, 0) / N
    dx = x - mean
    var = tl.sum(dx * dx, 0) / N
    std = tl.sqrt(var)
    tl.store(Out + row, std)


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty((B, 1), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _relu_std_kernel[(B,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
