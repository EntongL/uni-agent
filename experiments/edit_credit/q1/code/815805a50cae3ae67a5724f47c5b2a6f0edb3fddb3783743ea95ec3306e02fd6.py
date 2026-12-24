import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _f32_to_i64(v):
    # Robust float32 -> int64 value cast (truncation toward zero) that does not
    # rely on the backend's direct float->int64 conversion (which on this
    # Ascend target miscompiles to a float64 bit reinterpretation).
    #
    # For |v| < 2^24 the float32 value is an exact integer. We recover it from
    # the IEEE-754 bit pattern:
    #   bits = sign(1) | exp(8) | mant(23)
    #   value = (-1)^sign * mant_full * 2^(e - 127 - 23)
    # where mant_full = (1<<23) | mant for normal numbers.
    #
    # We compute the integer value by scaling: int(v) = round(v * 2^k) >> k is
    # not safe for negatives, so instead we use the standard identity that for
    # a finite float32 with |v| < 2^24, the integer value equals
    #   (bits with sign handled) -- but the simplest exact route is to do the
    #   arithmetic in float64 and let the *value* (not bits) carry through, then
    #   cast float64->int64. float64->int64 value cast is well supported.
    return v.to(tl.float64).to(tl.int64)


@triton.jit
def _sign_xor_kernel(X, XV, OUT,
                     B, C, H, W,
                     BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < B * C * H * W

    x = tl.load(X + offs, mask=mask)
    c = (offs // (H * W)) % C
    hw = offs % (H * W)
    xv = tl.load(XV + c * (H * W) + hw, mask=mask)

    # sign as int64 via integer logic (no float->int cast)
    pos = (x > 0).to(tl.int64)
    neg = (x < 0).to(tl.int64)
    s_i = pos - neg

    # xv float32 -> int64 value cast (truncation toward zero)
    xv_i = _f32_to_i64(xv)

    res = s_i ^ xv_i
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, xor_value_shape):
        super().__init__()
        self.input_shape = input_shape
        self.xor_value = nn.Parameter(torch.randn(xor_value_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, C, H, W), dtype=torch.int64, device=x.device)
        total = B * C * H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _sign_xor_kernel[grid](x, self.xor_value, out, B, C, H, W,
                               BLOCK_SIZE=BLOCK_SIZE)
        return out
