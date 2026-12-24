import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)

    # Mish(x) = x * tanh(softplus(x)) = x * tanh(ln(1 + exp(x)))
    # numerically stable softplus:
    # softplus(x) = max(x, 0) + ln(1 + exp(-|x|))
    ax = tl.abs(x)
    sp = tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-ax))
    t = tl.exp(2.0 * sp)
    tanh_sp = (t - 1.0) / (t + 1.0)
    mish = x * tanh_sp

    # / 2.0
    half = mish * 0.5

    # Hardsigmoid(x) = clamp(0.2 * x + 0.5, 0, 1)
    hs = 0.2 * half + 0.5
    hs = tl.maximum(tl.minimum(hs, 1.0), 0.0)

    tl.store(Y + offsets, hs, mask=mask)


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
