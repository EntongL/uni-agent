import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_val(x):
    # acos(x) = pi/2 - asin(x)
    # Singularity-free reduction: asin(x) = 2 * asin(inner)
    # where inner = x / (sqrt(2) * sqrt(1 + sqrt(1 - x*x))), |inner| <= 1/sqrt(2)
    xx = tl.minimum(tl.maximum(x, -1.0), 1.0)
    one_minus = tl.maximum(1.0 - xx * xx, 0.0)
    inner = xx / (1.4142135623730951 * tl.sqrt(1.0 + tl.sqrt(one_minus)))
    # Evaluate degree-14 Chebyshev series for asin on [-1/sqrt(2), 1/sqrt(2)]
    # using Clenshaw's algorithm. Coefficients c[k] for T_k.
    c0 = 0.0
    c1 = 0.7627589659710257
    c2 = 0.0
    c3 = 0.020868413991793653
    c4 = 0.0
    c5 = 0.0015860480008743206
    c6 = 0.0
    c7 = 0.0001598205621878713
    c8 = 0.0
    c9 = 0.000017426014752353397
    c10 = 0.0
    c11 = 0.000002113705098231648
    c12 = 0.0
    c13 = 0.000000276036687248211
    c14 = 0.0
    # Clenshaw
    b1 = c14
    b0 = c13 + inner * b1
    b1 = c12 + inner * b0 - b1
    b0 = c11 + inner * b1 - b0
    b1 = c10 + inner * b0 - b1
    b0 = c9 + inner * b1 - b0
    b1 = c8 + inner * b0 - b1
    b0 = c7 + inner * b1 - b0
    b1 = c6 + inner * b0 - b1
    b0 = c5 + inner * b1 - b0
    b1 = c4 + inner * b0 - b1
    b0 = c3 + inner * b1 - b0
    b1 = c2 + inner * b0 - b1
    b0 = c1 + inner * b1 - b0
    result = c0 + inner * b0 - b1
    asin_x = 2.0 * result
    return 1.5707963267948966 - asin_x


@triton.jit
def _acos_sum_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    total = tl.zeros((), dtype=tl.float32)
    for start in range(0, numel, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        y = _acos_val(x)
        total += tl.sum(y)
    tl.store(out_ptr, total)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        numel = x.numel()
        out = torch.empty((), device=x.device, dtype=torch.float32)
        BLOCK = 1024
        grid = (1,)
        _acos_sum_kernel[grid](x, out, numel, BLOCK=BLOCK)
        return out
