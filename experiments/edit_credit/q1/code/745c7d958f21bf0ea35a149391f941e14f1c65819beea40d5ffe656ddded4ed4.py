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
    xm = tl.maximum(x, 1e-12)  # |x| with a tiny floor
    y = tl.sqrt(tl.maximum(1.0 - x * x, 0.0))
    t = y / xm
    # atan(t) via log form: atan(t) = asin(t/sqrt(1+t^2)); use direct series-free
    # identity atan(t) = pi/2 - atan(1/t) for t>1, else small-angle; simpler:
    # use atan(t) = (log(1+it)-log(1-it)) ... not available. Use:
    # atan(t) = pi/4 * ... -> instead compute via arctan polynomial is overkill.
    # Use identity: atan(t) = asin(t / sqrt(1 + t*t)); asin also unavailable.
    # Fallback: numeric via exp/log: atan(t) = 0.5 * (pi/2 - ln((1 - i t)/(1 + i t)) / i)
    # Not feasible in real arithmetic. Use a well-known real-only formula:
    # atan(t) = ln(t + sqrt(1 + t^2)) - ln(sqrt(2) - 1)  (only for the atanh form)
    # Instead use the stable formula: atan(t) = 2*atan(t/(1+sqrt(1+t^2)))
    # which still needs atan. Use polynomial approximation for atan in [-1,1]:
    # reduce t to [0,1] then use Taylor-like minimax.
    # Reduce: if t > 1, atan(t) = pi/2 - atan(1/t)
    inv_t = tl.where(t > 1.0, 1.0 / t, t)
    # minimax poly for atan on [0,1]
    c1 = 1.0
    c3 = -0.3333333333333333
    c5 = 0.2
    c7 = -0.14285714285714285
    c9 = 0.11111111111111111
    t2 = inv_t * inv_t
    poly = inv_t * (c1 + t2 * (c3 + t2 * (c5 + t2 * (c7 + t2 * c9))))
    atan_t = tl.where(t > 1.0, half_pi - poly, poly)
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
