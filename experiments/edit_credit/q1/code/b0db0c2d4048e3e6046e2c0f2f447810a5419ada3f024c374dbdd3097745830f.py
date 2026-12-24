import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_relu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # Clamp input to valid acos domain [-1, 1].
    xc = tl.minimum(tl.maximum(x, -1.0), 1.0)
    # acos(x) = atan2(sqrt(1 - x^2), x), numerically stable across domain.
    one_minus = tl.maximum(1.0 - xc * xc, 0.0)
    sq = tl.sqrt(one_minus)
    ac = tl.math.atan2(sq, xc)
    # relu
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
