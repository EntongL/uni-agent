import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference forward (Model):
#   x = Mish(x)
#   x = x / 2.0
#   x = F.hardsigmoid(x)
#
# F.hardsigmoid default (beta=1/6, alpha=1/2):
#   clip(0.5 * x + 0.5, 0, 1)
# Mish(x) = x * tanh(softplus(x)), softplus(x) = log(1 + exp(x))
#
# Final value is always in [0, 1] (positive), so no negative-sign rounding
# concerns. We reproduce the formula directly with standard fp32 math.


@triton.jit
def _mish_hardsigmoid_kernel(x_ptr, out_ptr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    xv = tl.load(x_ptr + offs)
    sp = tl.log(1.0 + tl.exp(xv))                  # softplus
    mish = xv * tl.math.tanh(sp)                   # Mish
    y = mish * 0.5                                 # / 2.0
    hs = y * 0.5 + 0.5                             # 0.5*y + 0.5
    val = tl.minimum(tl.maximum(hs, 0.0), 1.0)     # clip to [0,1]
    tl.store(out_ptr + offs, val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x_flat = x.reshape(-1)
        out_flat = x_flat.new_empty(x_flat.shape)
        n = x_flat.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](x_flat, out_flat, BLOCK_SIZE=BLOCK_SIZE)
        return out_flat.reshape(x.shape)
