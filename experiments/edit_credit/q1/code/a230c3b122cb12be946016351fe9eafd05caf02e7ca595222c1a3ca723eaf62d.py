import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_abs_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    for start in range(base, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        tl.store(Y + offs, tl.abs(x * x), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        if n <= 0:
            return out
        BLOCK_SIZE = 512
        grid = triton.cdiv(n, BLOCK_SIZE)
        _pow_abs_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
