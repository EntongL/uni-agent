import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    f = tl.floor(x)
    fr = x - f
    is_half = (fr == 0.5)
    odd = (f % 2) == 1
    y = f + tl.where(is_half & odd, 1.0, tl.where(fr > 0.5, 1.0, 0.0))
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape=None):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _round_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
