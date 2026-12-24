import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_acos_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    x = tl.log2(x)
    # acos(x) = 2 * atan2(sqrt(1 - x^2), 1 + x)
    one = tl.full((), 1.0, dtype=x.dtype)
    s = tl.sqrt(tl.maximum(one - x * x, 0.0))
    x = 2.0 * tl.atan2(s, one + x)
    tl.store(Y + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log2_acos_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
