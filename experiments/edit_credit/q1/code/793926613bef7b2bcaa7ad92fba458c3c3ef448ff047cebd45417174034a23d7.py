import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_gelu_kernel(x_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    y = x * x
    # nn.GELU default (tanh) form in fp32: 0.5*y*(1 + tanh(a)), a = k*(y + c*y^3)
    # with k = sqrt(2/pi), c = 0.044715.  a is clamped to a finite band so that
    # for large |y| the tanh saturates to +-1 (out -> y, the exact GELU limit)
    # instead of hitting +-inf -> NaN.  Moderate-|y| values are unaffected by the
    # clamp and reproduce the reference GELU to fp32 precision.
    SQRT2_OVER_SQRTPI: tl.constexpr = 0.7978845608028653559
    c: tl.constexpr = 0.044715
    y3 = y * y
    y3 = y3 * y
    a = c * y3
    a = y + a
    a = SQRT2_OVER_SQRTPI * a
    a = tl.maximum(a, -100.0)
    a = tl.minimum(a, 100.0)
    tanh_val = tl.math.tanh(a)
    res = 0.5 * y * (1.0 + tanh_val)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elem = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _pow_gelu_kernel[grid](x, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out
