import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_max_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    c = tl.ceil(x)
    y = tl.maximum(c, tl.full((BLOCK_SIZE,), 0.5, tl.float32))
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _ceil_max_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
