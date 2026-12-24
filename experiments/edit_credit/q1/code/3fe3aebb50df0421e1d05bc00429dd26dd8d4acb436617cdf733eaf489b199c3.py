import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < n_elements
    x = tl.load(X + offs, mask=m)

    # reference: x = F.mish(x)  ->  x * tanh(softplus(x)) = x * tanh(log(1+exp(x)))
    sp = tl.log1p(tl.exp(x))
    e = tl.exp(sp)
    tanh_sp = (e - 1.0) / (e + 1.0)
    mish = x * tanh_sp

    # reference: x = x / 2.0
    half = mish * 0.5

    # reference: F.hardsigmoid(x) = clamp(0.2 * x + 0.5, 0, 1)
    hs = 0.2 * half + 0.5
    hs = tl.maximum(tl.minimum(hs, 1.0), 0.0)

    tl.store(Y + offs, hs, mask=m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](x, y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
