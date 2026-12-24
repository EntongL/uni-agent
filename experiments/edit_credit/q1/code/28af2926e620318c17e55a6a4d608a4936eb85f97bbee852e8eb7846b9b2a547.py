import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(x_ptr, out_ptr, height, width, BLOCK_H: tl.constexpr):
    batch = tl.program_id(0)
    w = tl.program_id(1)
    # x shape: (batch, 1, height, width); prod over dim=2 (height)
    # x[batch, 0, h, w] for h in [0, height)
    base = x_ptr + batch * height * width + w
    vals = tl.load(base + tl.arange(0, BLOCK_H) * width)
    # mish: x * tanh(softplus(x))
    softplus = tl.log(1.0 + tl.exp(vals))
    mish = vals * tl.math.tanh(softplus)
    result = tl.prod(mish, axis=0)
    tl.store(out_ptr + batch * width + w, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch, _, height, width = x.shape
        out = torch.empty((batch, 1, width), device=x.device, dtype=x.dtype)
        BLOCK_H = triton.next_power_of_2(height)
        _mish_prod_kernel[(batch, width)](x, out, height, width, BLOCK_H=BLOCK_H)
        return out
