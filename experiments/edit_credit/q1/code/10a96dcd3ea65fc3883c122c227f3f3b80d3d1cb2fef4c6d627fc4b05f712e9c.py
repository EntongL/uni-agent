import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_std_kernel(x_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(base + offs, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)

    n = tl.sum(tl.where(mask, 1.0, 0.0), 0)
    mean = tl.sum(x, 0) / n
    d = x - mean
    var = tl.sum(d * d, 0) / n
    std = tl.sqrt(var)

    out_base = out_ptr + row
    tl.store(out_base + offs, tl.full((BLOCK_SIZE,), std, dtype=x.dtype), mask=(offs == 0))


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, 1), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _relu_std_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
