import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    a = tl.abs(x)
    q = tl.floor(a * 0.63661977236758134308)  # a * 2/pi
    r = a - q * 1.57079632679489661923  # range reduce (<= pi/4)
    c = 1.0 - 0.5 * r * r
    c = c + 0.04166666666666666667 * r * r * (c - 1.0)
    c = c - 0.0013888888888888888889 * r * r * (c - 1.0)
    s = r * (1.0 - 0.16666666666666666667 * r * r)
    s = s + 0.0008333333333333333333 * r * r * (1.0 - 0.04166666666666666667 * r * r)
    even = (q & 1) == 0
    cosv = tl.where(even, c, s)
    out = tl.where(x < 0, -cosv, cosv)
    tl.store(out_ptr + offs, out, mask=mask)


@triton.jit
def _gelu_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)  # already fp16-rounded cos(x)
    t = x * 0.70710678118654752440
    z = t * t
    p = z * 1.52785995989308402872
    y = 0.34855462094653216484
    y = y * z + 1.45415424383955785582
    y = y * z + 3.36907645100058362624
    y = y * z + 2.97923441991190284850
    y = y * z + 1.78482553868331738892
    y = y * z + 1.06140542997102046870
    y = y * z + 1.00000000000000000000
    erf = (t * y) / (y * y + 0.50498663103483533540)
    out = 0.5 * x * (1.0 + erf)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        c = torch.empty_like(x)
        _cos_kernel[grid](x, c, N, BLOCK=BLOCK)
        out = torch.empty_like(x)
        _gelu_kernel[grid](c, out, N, BLOCK=BLOCK)
        return out
