import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _atan_unit(t):
    # atan(t) for |t| <= 1 via polynomial: atan(t) = t * P(t*t)
    # Coefficients fit (least squares, degree 8 in z) for atan(t)/t on [0, 1].
    z = t * t
    p = 3.04966705138506921e-03
    p = p * z - 1.68263616143288219e-02
    p = p * z + 4.38540185294411314e-02
    p = p * z - 7.59669149561642693e-02
    p = p * z + 1.06813726330660497e-01
    p = p * z - 1.42131856800276291e-01
    p = p * z + 1.99937150631205068e-01
    p = p * z - 3.33331207430004273e-01
    p = p * z + 9.99999988082302171e-01
    return t * p


@triton.jit
def _acos_val(x):
    # acos(x) piecewise to keep the sqrt argument in [0, 1]:
    #   x >= 0: 2 * atan(sqrt((1 - x) / (1 + x)))
    #   x <  0: pi - 2 * atan(sqrt((1 + x) / (1 - x)))
    xx = tl.minimum(tl.maximum(x, -1.0), 1.0)
    pos = xx >= 0
    denom_pos = tl.maximum(1.0 + xx, 1e-30)
    ratio_pos = (1.0 - xx) / denom_pos
    a_pos = 2.0 * _atan_unit(tl.sqrt(tl.maximum(ratio_pos, 0.0)))
    denom_neg = tl.maximum(1.0 - xx, 1e-30)
    ratio_neg = (1.0 + xx) / denom_neg
    a_neg = 3.141592653589793 - 2.0 * _atan_unit(tl.sqrt(tl.maximum(ratio_neg, 0.0)))
    return tl.where(pos, a_pos, a_neg)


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
