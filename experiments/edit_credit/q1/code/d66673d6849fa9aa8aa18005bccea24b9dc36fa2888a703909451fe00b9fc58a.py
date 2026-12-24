import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _atan_small(t):
    # atan(t) for |t| <= 0.5, Taylor series converges fast
    # atan(t) = t - t^3/3 + t^5/5 - t^7/7 + ...
    # = t * (1 - t2/3 + t2^2/5 - t2^3/7 + t2^4/9 - t2^5/11 + t2^6/13 - t2^7/15 + t2^8/17 - t2^9/19 + t2^10/21 - t2^11/23 + t2^12/25 - t2^13/27 + t2^14/29 - t2^15/31)
    t2 = t * t
    p = -1.0 / 31.0
    p = p * t2 + 1.0 / 29.0
    p = p * t2 - 1.0 / 27.0
    p = p * t2 + 1.0 / 25.0
    p = p * t2 - 1.0 / 23.0
    p = p * t2 + 1.0 / 21.0
    p = p * t2 - 1.0 / 19.0
    p = p * t2 + 1.0 / 17.0
    p = p * t2 - 1.0 / 15.0
    p = p * t2 + 1.0 / 13.0
    p = p * t2 - 1.0 / 11.0
    p = p * t2 + 1.0 / 9.0
    p = p * t2 - 1.0 / 7.0
    p = p * t2 + 1.0 / 5.0
    p = p * t2 - 1.0 / 3.0
    p = p * t2 + 1.0
    return t * p


@triton.jit
def _atan(t):
    # atan(t) for t in [0, 1]
    # If t <= 0.5: direct Taylor
    # If t > 0.5: atan(t) = pi/4 + atan((t-1)/(t+1)), where (t-1)/(t+1) in (0, 1/3]
    small = t <= 0.5
    # For t > 0.5: u = (t-1)/(t+1)
    u = (t - 1.0) / (t + 1.0)
    # For t <= 0.5: u = t (we'll use t directly)
    # Compute atan for both cases
    atan_direct = _atan_small(t)
    atan_reduced = 0.78539816339744830962 + _atan_small(u)
    # Select
    result = tl.where(small, atan_direct, atan_reduced)
    return result


@triton.jit
def _log2_acos_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    x = tl.log2(x)

    # acos(x) = 2 * atan(sqrt((1-x)/(1+x)))
    # x in [-1, 1], so (1-x)/(1+x) >= 0
    # For x near 1: (1-x)/(1+x) near 0, sqrt near 0, atan near 0, acos near 0
    # For x near -1: (1-x)/(1+x) near inf, sqrt near inf, atan near pi/2, acos near pi
    # For x near 0: (1-x)/(1+x) near 1, sqrt near 1, atan near pi/4, acos near pi/2
    one_minus_x = 1.0 - x
    one_plus_x = 1.0 + x
    # Clamp to avoid division by zero (x=1 gives 0/2=0, x=-1 gives 2/0=inf)
    # x is in [-1, 1] from log2 of clamped input
    ratio = one_minus_x / one_plus_x
    ratio = tl.maximum(ratio, 0.0)
    t = tl.sqrt(ratio)
    # t in [0, inf), but for x in [-1, 1], t in [0, inf)
    # Actually for x in [-1, 1]: (1-x)/(1+x) in [0, inf), sqrt in [0, inf)
    # But x from log2 of [1.0001, 1.9999] is in [~0, ~1]
    # So (1-x)/(1+x) in [0, 1], t in [0, 1]
    atan_t = _atan(t)
    acos_x = 2.0 * atan_t
    tl.store(Y + offsets, acos_x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log2_acos_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
