import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_relu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)

    # This Triton build exposes no inverse-trig ops, so compute acos(x)
    # = pi/2 - asin(x) with a Maclaurin series for asin on [-1, 1].
    # asin(x) = sum_{k>=0} c_k * x^(2k+1), c_k = (2k)! / (4^k (k!)^2 (2k+1)).
    # Clamping to [-1, 1] keeps the series in its convergence domain.
    xc = tl.minimum(tl.maximum(x, -1.0), 1.0)

    # Horner evaluation of the odd polynomial in t = x^2.
    t = xc * xc
    # coefficients c_0..c_10
    c0 = 1.0
    c1 = 0.16666666666666666
    c2 = 0.075
    c3 = 0.04464285714285714
    c4 = 0.03038194444444444
    c5 = 0.02237215909090909
    c6 = 0.01734305555555555
    c7 = 0.01378515625
    c8 = 0.01121520997375332
    c9 = 0.00935558180232558
    c10 = 0.00798170137174211

    p = c10
    p = p * t + c9
    p = p * t + c8
    p = p * t + c7
    p = p * t + c6
    p = p * t + c5
    p = p * t + c4
    p = p * t + c3
    p = p * t + c2
    p = p * t + c1
    p = p * t + c0
    asin_x = xc * p

    y = 1.57079632679489661923 - asin_x
    y = tl.maximum(y, 0.0)
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_relu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
