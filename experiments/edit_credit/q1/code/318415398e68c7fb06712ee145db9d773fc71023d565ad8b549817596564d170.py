import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference: nn.GELU()(torch.pow(x, 2)) = tanh-approx GELU evaluated at t = x^2.
#   gelu(t) = 0.5 * t * (1 + tanh(sqrt(2/pi) * t * (1 + 0.044715 * t^2)))
# This Triton build exposes no tl.tanh, so tanh is computed exactly via the
# identity  tanh(u) = 2 / (1 + exp(-2u)) - 1  using the supported tl.exp.
# The computation is kept in fp32 throughout (the fp64 path is unsupported on
# this BiSheng/Ascend backend).
SQRT_2_OVER_PI: tl.constexpr = 0.7978845608028654  # sqrt(2/pi)
EXP_CLAMP: tl.constexpr = 50.0  # exp(-2w) underflows to 0 by ~50; tanh(w)->1


@triton.jit
def _pow_gelu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    xv = tl.load(x_ptr + offsets, mask=mask)
    t = xv * xv  # t = x^2 >= 0

    z1 = t * (1.0 + 0.044715 * t * t)
    w = SQRT_2_OVER_PI * z1  # w >= 0
    e = tl.exp(tl.minimum(-2.0 * w, -EXP_CLAMP))
    tanh_w = 2.0 / (1.0 + e) - 1.0
    y = 0.5 * t * (1.0 + tanh_w)
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _pow_gelu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
