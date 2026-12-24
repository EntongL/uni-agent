import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x_f = x.to(tl.float32)
    # Mish: x * tanh(softplus(x)) ; softplus = log(1 + exp(x))
    sp = tl.log(1.0 + tl.exp(x_f))
    mish = x_f * tl.math.tanh(sp)
    y = mish / 2.0
    # hardsigmoid(x) = clip(0.2 * x + 0.5, 0, 1)
    hs = 0.2 * y + 0.5
    hs = tl.minimum(tl.maximum(hs, 0.0), 1.0)
    tl.store(out_ptr + offs, hs.to(x.dtype), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
