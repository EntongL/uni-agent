import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _sqrt_log1p_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # torch.sqrt(x); torch.log1p(sqrt(x)). sqrt(x) is in [0, sqrt(max_x)] ~ [0,1],
    # so tl.log1p(x) would be wrong math here: log1p(s) with s=sqrt(x) != sqrt(x)+1.
    # Compute ln(1 + sqrt(x)) directly with libdevice log1p on the sqrt value.
    s = tl.sqrt(x)
    y = libdevice.log1p(s)
    tl.store(Y + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 512
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sqrt_log1p_kernel[(grid,)](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
