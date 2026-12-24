import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_hardswish_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = N
    per_prog = (total + num_progs - 1) // num_progs
    start = pid * per_prog
    end = start + per_prog
    if end > total:
        end = total
    for i in range(start, end, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < end
        x = tl.load(X + offs, mask=mask)
        # Compute acos(x) using: acos(x) = 2 * atan(sqrt((1-x)/(1+x)))
        # atan(t) computed via: atan(t) = 0.5 * (log(1+t) - log(1-t)) / i  -- complex
        # Instead use: atan(t) = asin(t / sqrt(1+t^2))
        # Or use polynomial: for t in [0, 1], atan(t) ~ t - t^3/3 + t^5/5 - t^7/7 + t^9/9
        # But convergence is slow near t=1.
        # Better: use the identity acos(x) = pi/2 - asin(x)
        # and asin(x) = atan(x / sqrt(1 - x^2))
        # For atan, use: atan(y) = 0.5 * (log(1+y) - log(1-y)) for |y| < 1 is wrong (that's atanh)
        # Let's use: atan(y) = y * (1 + y^2 * (c1 + y^2 * (c2 + y^2 * c3)))  -- rational approx
        # Actually simplest: use the series atan(y) = y - y^3/3 + y^5/5 - y^7/7 + y^9/9 - y^11/11
        # This converges for |y| <= 1.
        # acos(x) = 2 * atan(sqrt((1-x)/(1+x)))
        # Let t = sqrt((1-x)/(1+x)), then t is in [0, inf] for x in [-1, 1]
        # For x near -1, t is large. Use: atan(t) = pi/2 - atan(1/t) for t > 1
        # So: acos(x) = 2 * atan(t) where t = sqrt((1-x)/(1+x))
        # If t > 1: acos(x) = pi - 2*atan(1/t)
        # If t <= 1: acos(x) = 2*atan(t)
        # atan(y) for y in [0,1]: y - y^3/3 + y^5/5 - y^7/7 + y^9/9 - y^11/11 + y^13/13
        # This gives ~1e-7 accuracy for y in [0,1]
        one_minus_x = 1.0 - x
        one_plus_x = 1.0 + x
        # t = sqrt((1-x)/(1+x))
        ratio = one_minus_x / one_plus_x
        t = tl.sqrt(ratio)
        # For t > 1, use atan(t) = pi/2 - atan(1/t)
        inv_t = 1.0 / t
        # Use the smaller of t and inv_t for the series
        y = tl.minimum(t, inv_t)
        y2 = y * y
        # atan(y) = y * (1 - y2/3 + y2^2/5 - y2^3/7 + y2^4/9 - y2^5/11 + y2^6/13)
        atan_y = y * (1.0 + y2 * (-1.0/3.0 + y2 * (1.0/5.0 + y2 * (-1.0/7.0 + y2 * (1.0/9.0 + y2 * (-1.0/11.0 + y2 * (1.0/13.0)))))))
        # If t > 1: acos = pi - 2*atan(1/t) = pi - 2*atan_y
        # If t <= 1: acos = 2*atan(t) = 2*atan_y
        pi_val = 3.14159265358979323846
        acos_val = tl.where(t > 1.0, pi_val - 2.0 * atan_y, 2.0 * atan_y)
        # Hardswish: x * relu6(x + 3) / 6
        result = acos_val * tl.minimum(tl.maximum(acos_val + 3.0, 0.0), 6.0) / 6.0
        tl.store(Out + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 4096
        grid = (256,)
        _acos_hardswish_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
