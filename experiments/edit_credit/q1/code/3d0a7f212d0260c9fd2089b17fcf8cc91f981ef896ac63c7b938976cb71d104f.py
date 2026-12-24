import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra.cann.libdevice import acos as _ld_acos


@triton.jit
def _acos_relu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # Clamp input to valid acos domain [-1, 1] to match torch.acos finite behavior on in-domain data.
    xc = tl.minimum(tl.maximum(x, -1.0), 1.0)
    ac = _ld_acos(xc)
    # relu(acos(x)): acos in [0, pi] is nonnegative, but apply relu faithfully.
    res = tl.maximum(ac, 0.0)
    tl.store(Y + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_relu_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
