import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask).to(tl.float32)
    # mish(x) = x * softplus(x); stable softplus = log(exp(x) + 1)
    e = tl.exp(x)
    softplus = tl.log(e + 1.0)
    mish = x * softplus
    # hardsigmoid(y) = clamp(0.2*y + 0.5, 0, 1)
    hs = 0.1 * mish + 0.5
    hs = tl.maximum(0.0, tl.minimum(1.0, hs))
    tl.store(Y + offs, hs.to(Y.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
