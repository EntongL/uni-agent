import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_neg_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = -tl.ceil(x)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        BLOCK_SIZE = 128
        total = x.numel()
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _ceil_neg_kernel[grid](x, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
