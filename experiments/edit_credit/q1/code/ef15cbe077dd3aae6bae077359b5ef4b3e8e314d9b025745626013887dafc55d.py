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
    x = tl.load(X + offs, mask=mask)

    # softplus(x) = ln(1 + exp(x)) = max(x, 0) + ln(1 + exp(-|x|))
    ax = tl.maximum(x, 0.0)
    sp = ax + tl.log(1.0 + tl.exp(-tl.abs(x)))
    # mish(x) = x * softplus(x)
    mish = x * sp
    # / 2.0
    h = mish / 2.0
    # hardsigmoid(h) = clamp(h/6 + 0.5, 0, 1)
    ys = h * (1.0 / 6.0) + 0.5
    ys = tl.maximum(0.0, tl.minimum(1.0, ys))
    tl.store(Y + offs, ys, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
