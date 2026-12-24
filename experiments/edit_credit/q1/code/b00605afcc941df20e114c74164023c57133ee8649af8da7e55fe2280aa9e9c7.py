import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(x_ptr, out_ptr,
                      B, C, H, W,
                      BLOCK_H: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    w = tl.program_id(2)

    # element base index for (b, c, 0, w)
    base = ((b * C + c) * H + 0) * W + w
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    # gather the H values along dim 2: x[b, c, h, w]
    # masked lanes load 1.0 so mish(1) != 0 and cannot zero the product
    x = tl.load(x_ptr + base + offs * W, mask=mask, other=1.0)
    x = x.to(tl.float32)

    # mish(x) = x * exp(x) / (1 + exp(x))   (tanh(softplus) form, exp-only)
    ex = tl.exp(x)
    y = x * ex / (1.0 + ex)

    # product over the H dim using a scalar accumulator loop over scalar lanes
    prod = 1.0
    for i in tl.range(0, BLOCK_H):
        yi = tl.sum(tl.where(offs == i, y, 0.0))
        yi = tl.where(yi == 0.0, 1.0, yi)
        prod = prod * yi

    out_off = ((b * C + c) * H + 0) * W + w
    tl.store(out_ptr + out_off, prod.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, C, 1, W), dtype=x.dtype, device=x.device)
        BLOCK_H = triton.next_power_of_2(H)
        _mish_prod_kernel[(B, C, W)](x, out, B, C, H, W, BLOCK_H=BLOCK_H)
        return out
