import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maximum_div_kernel(xp, x_self, y_in, scalar, out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(xp + offs, mask=mask)
    x_self = tl.load(x_self + offs, mask=mask)
    y_in = tl.load(y_in + offs, mask=mask)
    a = tl.maximum(x, x_self)
    b = y_in / scalar
    out_val = tl.maximum(a, b)
    tl.store(out + offs, out_val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, x_shape, y_shape, scalar):
        super().__init__()
        self.scalar = scalar
        self.x = nn.Parameter(torch.randn(x_shape))
        self.y = nn.Parameter(torch.randn(y_shape))

    def forward(self, x, y):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _maximum_div_kernel[grid](x, self.x, y, self.scalar, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
