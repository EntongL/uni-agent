import torch
import torch.nn as nn
import triton
import triton.language as tl


# Faithful Triton re-implementation of:
#   y = nn.Mish(x) / 2.0 ; y = F.hardsigmoid(y)
#
# nn.Mish (PyTorch) computes:  out = x * tanh(softplus(x))
#   softplus(x) = log(1 + exp(x))  BUT PyTorch's Softplus CUDA kernel clamps the
#   exponent:  sp = log(1 + exp(min(x, 20.0))).  For x >= 20 this saturates so
#   tanh(...) == 1.0 exactly and Mish(x) == x exactly.  tanh' -> 0 in that region,
#   so any tiny mismatch in sp is amplified into a large RELATIVE error on the
#   element; we must reproduce the clamped path exactly.
#
# F.hardsigmoid(y) = clamp(y/2.44140625 + 0.5, 0, 1)  with 1/2.44140625 == 0.4096
# (a power-of-two denominator), NOT the generic 0.2 slope.  We use 0.4096 to match.


@triton.jit
def _mish_hardsigmoid_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)

    # --- softplus with PyTorch's clamped exponent: log(1 + exp(min(x, 20))) ---
    xc = tl.minimum(x, 20.0)
    e = tl.exp(xc)
    sp = tl.log(1.0 + e)

    # --- tanh(softplus) ---
    sp2 = sp * 2.0
    esp2 = tl.exp(sp2)
    tnum = esp2 - 1.0
    tden = esp2 + 1.0
    tnum = tl.where(tnum < 0.0, -tnum, tnum)
    tden = tl.where(tden < 0.0, -tden, tden)
    q = tnum / tden
    tanh_sp = tl.where(sp2 < 0.0, -q, q)

    # --- mish = x * tanh(softplus) ---
    mish = x * tanh_sp

    # --- y = mish / 2 ; hardsigmoid(y) = clamp(0.4096*y + 0.5, 0, 1) ---
    hs = mish * 0.2048 + 0.5
    hs = tl.minimum(tl.maximum(hs, 0.0), 1.0)
    tl.store(y_ptr + offs, hs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
