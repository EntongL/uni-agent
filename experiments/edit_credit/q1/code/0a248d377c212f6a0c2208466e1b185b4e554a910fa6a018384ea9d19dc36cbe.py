import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_max_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    xc = tl.ceil(x)
    res = tl.maximum(xc, 0.5)
    tl.store(Y + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _ceil_max_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
