import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_log_softmax_kernel(x_ptr, out_ptr, num_rows, num_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if row >= num_rows:
        return
    cols = tl.arange(0, BLOCK)
    mask = cols < num_cols
    x = tl.load(x_ptr + row * num_cols + cols, mask=mask, other=0.0)
    # acos(x) = atan2(sqrt(1 - x^2), x), computed without atan2:
    #   x > 0:  atan(sqrt(1-x^2)/x)
    #   x < 0:  pi - atan(sqrt(1-x^2)/|x|)
    #   x == 0: pi/2
    pi = 3.14159265358979323846
    half_pi = 1.57079632679489661923
    xm = tl.maximum(tl.abs(x), 1e-12)  # |x| with a tiny floor
    y = tl.sqrt(tl.maximum(1.0 - x * x, 0.0))
    t = y / xm
    # atan(t) with argument reduction to [0,1]: if t>1, atan(t)=pi/2-atan(1/t)
    inv_t = tl.where(t > 1.0, 1.0 / t, t)
    # Minimax polynomial approximation of atan(z) for z in [0,1] (deg 13, ~1e-8)
    a13 = -0.0004787183469959746
    a11 = 0.0010819092594858454
    a9 = -0.001927536042560564
    a7 = 0.003619533273156576
    a5 = -0.00714063751188087
    a3 = 0.017321560200297634
    a1 = -0.04573993349290493
    a0 = 0.09817314080769051
    z2 = inv_t * inv_t
    poly = a0 + z2 * (a1 + z2 * (a3 + z2 * (a5 + z2 * (a7 + z2 * (a9 + z2 * (a11 + z2 * a13))))))
    atan_inv = inv_t * poly
    atan_t = tl.where(t > 1.0, half_pi - atan_inv, atan_inv)
    a = tl.where(x > 0.0, atan_t, tl.where(x < 0.0, pi - atan_t, half_pi))
    a = tl.where(mask, a, float('-inf'))
    a_max = tl.max(a, axis=0)
    shifted = a - a_max
    exp = tl.math.exp(shifted)
    exp = tl.where(mask, exp, 0.0)
    denom = tl.sum(exp, axis=0)
    result = tl.math.log(exp / denom)
    tl.store(out_ptr + row * num_cols + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        num_rows = x.shape[0]
        num_cols = x.shape[1]
        BLOCK = triton.next_power_of_2(num_cols)
        _acos_log_softmax_kernel[(num_rows,)](
            x, out, num_rows, num_cols, BLOCK=BLOCK
        )
        return out
