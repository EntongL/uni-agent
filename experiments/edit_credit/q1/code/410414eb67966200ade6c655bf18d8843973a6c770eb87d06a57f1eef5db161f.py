import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_combine(a, b):
    return a * b


@triton.jit
def _mish_prod_kernel(x_ptr, out_ptr, height, width, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    batch = tl.program_id(0)
    # Load the full (height, width) plane contiguously as a 2D block
    base = x_ptr + batch * height * width
    offsets = tl.arange(0, BLOCK_H)[:, None] * width + tl.arange(0, BLOCK_W)[None, :]
    vals = tl.load(base + offsets)
    softplus = tl.log(1.0 + tl.exp(vals))
    mish = vals * tl.math.tanh(softplus)
    # Reduce over axis 0 (height) to get (BLOCK_W,) result
    result = tl.reduce(mish, axis=0, combine_fn=_mul_combine)
    tl.store(out_ptr + batch * width + tl.arange(0, BLOCK_W), result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch, _, height, width = x.shape
        out = torch.empty((batch, 1, width), device=x.device, dtype=x.dtype)
        BLOCK_H = triton.next_power_of_2(height)
        BLOCK_W = triton.next_power_of_2(width)
        _mish_prod_kernel[(batch,)](x, out, height, width, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
