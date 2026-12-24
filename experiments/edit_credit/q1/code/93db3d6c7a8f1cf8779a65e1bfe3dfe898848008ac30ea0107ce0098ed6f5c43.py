import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_abs_kernel(X, Y, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < X.numel()
    x = tl.load(X + offs, mask=mask)
    y = x * x
    y = tl.abs(y)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _pow_abs_kernel[(grid,)](x, out, BLOCK_SIZE=BLOCK_SIZE)
        return out
