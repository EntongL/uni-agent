import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_sign_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    x = tl.log(x + 1.0)
    pos = x > 0
    neg = x < 0
    out = tl.where(pos, 1.0, tl.where(neg, -1.0, 0.0))
    tl.store(Y + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log1p_sign_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
