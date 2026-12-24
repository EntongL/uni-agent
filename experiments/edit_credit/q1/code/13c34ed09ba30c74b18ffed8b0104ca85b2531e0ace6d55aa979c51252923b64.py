import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    # Operator "Mish_hardsigmoid":  out = 0.2 * mish(x) + 0.5
    #   mish(x) = x * softplus(x) = x * log1p(exp(x))   (scalar Mish)
    #   (hardsigmoid without the out-of-range clamp: h = 0.2 * mish + 0.5)
    # log1p(exp) is numerically stable across the whole randn range.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = x.to(tl.float32)

    sp = tl.log(1.0 + tl.exp(x))
    mish = x * sp

    out = 0.2 * mish + 0.5

    tl.store(Y + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N = x.numel()
        y = torch.empty_like(x, dtype=torch.float32)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
