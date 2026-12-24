import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_min_kernel(X, Out, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < 1
    x = tl.load(X + offs, mask=mask, other=0.0)
    # Compute acos(x) using: acos(x) = 2 * atan(sqrt((1-x)/(1+x)))
    # For x in [-1, 1], t = sqrt((1-x)/(1+x)) >= 0
    # If t <= 1: atan(t) = t - t^3/3 + t^5/5 - t^7/7 + ...
    # If t > 1: atan(t) = pi/2 - atan(1/t)
    # So: acos(x) = 2*atan(t) if t<=1, else pi - 2*atan(1/t)
    # Clamp x to [-1, 1] to avoid NaN
    x_clamped = tl.minimum(tl.maximum(x, -1.0), 1.0)
    # t = sqrt((1-x)/(1+x))
    # Handle x=1 case: t=0, acos(1)=0
    # Handle x=-1 case: t=inf, acos(-1)=pi
    one_plus_x = 1.0 + x_clamped
    one_minus_x = 1.0 - x_clamped
    # Avoid division by zero when x=1
    ratio = one_minus_x / tl.maximum(one_plus_x, 1e-7)
    t = tl.sqrt(ratio)
    # Compute atan(t) using series for t <= 1, and pi/2 - atan(1/t) for t > 1
    # Use: if t <= 1, atan(t) = t*(1 - t^2/3 + t^4/5 - t^6/7 + t^8/9 - t^10/11 + t^12/13)
    # if t > 1, atan(t) = pi/2 - (1/t)*(1 - 1/(3*t^2) + 1/(5*t^4) - 1/(7*t^6) + 1/(9*t^8) - 1/(11*t^10) + 1/(13*t^12))
    t2 = t * t
    # Series for atan(t) when t <= 1: t - t^3/3 + t^5/5 - t^7/7 + t^9/9 - t^11/11 + t^13/13
    atan_t = t * (1.0 + t2 * (-1.0/3.0 + t2 * (1.0/5.0 + t2 * (-1.0/7.0 + t2 * (1.0/9.0 + t2 * (-1.0/11.0 + t2 * (1.0/13.0)))))))
    # For t > 1: use 1/t
    inv_t = 1.0 / tl.maximum(t, 1e-7)
    inv_t2 = inv_t * inv_t
    atan_inv_t = inv_t * (1.0 + inv_t2 * (-1.0/3.0 + inv_t2 * (1.0/5.0 + inv_t2 * (-1.0/7.0 + inv_t2 * (1.0/9.0 + inv_t2 * (-1.0/11.0 + inv_t2 * (1.0/13.0)))))))
    pi_half = 1.5707963267948966
    atan_val = tl.where(t <= 1.0, atan_t, pi_half - atan_inv_t)
    acos_val = 2.0 * atan_val
    # Handle edge case x = -1: acos(-1) = pi
    acos_val = tl.where(x_clamped <= -1.0 + 1e-7, 3.141592653589793, acos_val)
    result = tl.minimum(acos_val, 0.5)
    tl.store(Out + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty_like(x)
        _acos_min_kernel[(1,)](x, out, BLOCK_SIZE=1)
        return out
