import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    m = offs < n_elements
    x = tl.load(X + offs, mask=m)

    # Mish(x) = x * tanh(softplus(x)), numerically stable.
    sp = tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x)))
    t = tl.exp(2.0 * sp)
    tanh_sp = (t - 1.0) / (t + 1.0)
    mish = x * tanh_sp

    # x/2 then F.hardsigmoid -> clamp(mish + 1, 0, 1)
    hs = mish + 1.0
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
