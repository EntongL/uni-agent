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
    v = tl.math.log(x + 1.0)
    out = tl.where(v > 0, 1.0, tl.where(v < 0, -1.0, 0.0))
    tl.store(Y + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _log1p_sign_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
