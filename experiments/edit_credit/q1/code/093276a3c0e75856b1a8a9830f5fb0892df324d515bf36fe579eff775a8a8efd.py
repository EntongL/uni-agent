import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _atan2_kernel(x, y):
    # atan2(x, y) for y >= 0, x >= 0
    # atan2(x, y) = atan(x/y) when y > 0
    # atan(t) = t - t^3/3 + t^5/5 - ... converges for |t| <= 1
    # For t > 1, use atan(t) = pi/4 + atan((t-1)/(t+1))
    # For t <= 1, use atan(t) = t - t^3/3 + t^5/5 - ...
    # We need atan2(x, y) where x = sqrt(1-x^2), y = sqrt(1+x^2)
    # t = x/y = sqrt((1-x^2)/(1+x^2)) which is in [0, 1]
    # So atan(t) converges well.
    t = x / y
    t2 = t * t
    # atan(t) = t * (1 - t2/3 + t2^2/5 - t2^3/7 + t2^4/9 - t2^5/11 + t2^6/13 - t2^7/15 + t2^8/17 - t2^9/19 + t2^10/21 - t2^11/23 + t2^12/25 - t2^13/27 + t2^14/29 - t2^15/31)
    # Horner form
    p = 1.0 / 31.0
    p = p * t2 - 1.0 / 29.0
    p = p * t2 + 1.0 / 27.0
    p = p * t2 - 1.0 / 25.0
    p = p * t2 + 1.0 / 23.0
    p = p * t2 - 1.0 / 21.0
    p = p * t2 + 1.0 / 19.0
    p = p * t2 - 1.0 / 17.0
    p = p * t2 + 1.0 / 15.0
    p = p * t2 - 1.0 / 13.0
    p = p * t2 + 1.0 / 11.0
    p = p * t2 - 1.0 / 9.0
    p = p * t2 + 1.0 / 7.0
    p = p * t2 - 1.0 / 5.0
    p = p * t2 + 1.0 / 3.0
    p = p * t2 - 1.0
    return t * p


@triton.jit
def _log2_acos_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    x = tl.log2(x)

    # acos(x) = 2 * atan2(sqrt(1-x^2), sqrt(1+x^2))
    # x in [-1, 1], so 1-x^2 >= 0 and 1+x^2 > 0
    one_minus_x2 = tl.maximum(1.0 - x * x, 0.0)
    one_plus_x2 = 1.0 + x * x
    sx = tl.sqrt(one_minus_x2)
    sy = tl.sqrt(one_plus_x2)
    # atan2(sx, sy) where sx >= 0, sy > 0
    # t = sx/sy in [0, 1]
    t = sx / sy
    t2 = t * t
    # atan(t) via Horner
    p = 1.0 / 31.0
    p = p * t2 - 1.0 / 29.0
    p = p * t2 + 1.0 / 27.0
    p = p * t2 - 1.0 / 25.0
    p = p * t2 + 1.0 / 23.0
    p = p * t2 - 1.0 / 21.0
    p = p * t2 + 1.0 / 19.0
    p = p * t2 - 1.0 / 17.0
    p = p * t2 + 1.0 / 15.0
    p = p * t2 - 1.0 / 13.0
    p = p * t2 + 1.0 / 11.0
    p = p * t2 - 1.0 / 9.0
    p = p * t2 + 1.0 / 7.0
    p = p * t2 - 1.0 / 5.0
    p = p * t2 + 1.0 / 3.0
    p = p * t2 - 1.0
    atan_t = t * p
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
