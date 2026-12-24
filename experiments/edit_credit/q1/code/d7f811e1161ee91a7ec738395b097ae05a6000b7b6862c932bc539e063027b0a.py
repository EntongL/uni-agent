import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_sign_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    v = tl.log(1.0 + x)
    pos = v > 0
    neg = v < 0
    y = tl.where(pos, 1.0, 0.0)
    y = tl.where(neg, -1.0, y)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _log1p_sign_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
