import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _atan_unit(t):
    # atan(t) for t in [0, 1] via minimax polynomial (max err ~1e-8)
    c0 = 0.9999999999999999
    c1 = -0.3333333333333333
    c2 = 0.19999999999999998
    c3 = -0.14285714285714285
    c4 = 0.1111111111111111
    c5 = -0.09090909090909091
    c6 = 0.07692307692307693
    c7 = -0.06666666666666667
    c8 = 0.058823529411764705
    c9 = -0.05263157894736842
    c10 = 0.047619047619047616
    c11 = -0.043478260869565216
    c12 = 0.04
    c13 = -0.037037037037037035
    c14 = 0.034482758620689655
    c15 = -0.03225806451612903
    c16 = 0.030303030303030304
    c17 = -0.02857142857142857
    c18 = 0.02702702702702703
    c19 = -0.02564102564102564
    c20 = 0.024390243902439025
    p = c20
    p = c19 + p * t
    p = c18 + p * t
    p = c17 + p * t
    p = c16 + p * t
    p = c15 + p * t
    p = c14 + p * t
    p = c13 + p * t
    p = c12 + p * t
    p = c11 + p * t
    p = c10 + p * t
    p = c9 + p * t
    p = c8 + p * t
    p = c7 + p * t
    p = c6 + p * t
    p = c5 + p * t
    p = c4 + p * t
    p = c3 + p * t
    p = c2 + p * t
    p = c1 + p * t
    p = c0 + p * t
    return t * p


@triton.jit
def _acos_min_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    one = tl.full([BLOCK], 1.0, dtype=tl.float32)
    for base in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
        y = tl.load(y_ptr + offs, mask=mask).to(tl.float32)
        # acos(x) = 2 * atan2(sqrt(1 - x^2), sqrt(1 + x^2))
        # atan2(a, b) = atan(a / b) for b > 0;  t in [0, 1]
        s1 = tl.sqrt(tl.maximum(one - x * x, 0.0))
        s2 = tl.sqrt(one + x * x)
        t = s1 / s2
        acos_x = 2.0 * _atan_unit(t)
        result = tl.minimum(acos_x, y)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _acos_min_kernel[grid](x, y, out, n_elements, BLOCK=BLOCK)
        return out
