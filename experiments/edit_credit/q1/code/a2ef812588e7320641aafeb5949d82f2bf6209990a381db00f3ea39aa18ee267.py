import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _f32_trunc_to_i64(v):
    # float32 -> int64 truncation toward zero, using ONLY float32 + integer ops.
    # The Ascend BiSheng backend does not support float32->float64 casts, and
    # its direct float32->int64 value cast miscompiles, so we recover the
    # integer value from the IEEE-754 bit pattern.
    #
    # bits b = s(1) | e(8) | m(23).  For a normal number:
    #   value = (-1)^s * (2^23 + m) * 2^(e - 150)
    # For |v| < 2^24 (true for randn) the integer part is:
    #   e < 127            -> 0            (|v| < 1)
    #   127 <= e <= 150    -> (2^23 + m) >> (150 - e)
    #   e > 150            -> (2^23 + m) << (e - 150)
    b = v.to(tl.int32, bitcast=True)
    s = (b >> 31) & 1
    e = (b >> 23) & 0xFF
    m = b & 0x7FFFFF
    sig = (1 << 23) + m  # 2^23 + m, fits int32 (<= 2^24)

    # clamp shifts to >= 0 so the discarded branch never performs an undefined
    # negative shift; the correct branch is selected by tl.where below.
    r = 150 - e
    r = tl.where(r < 0, 0, r)
    sh = e - 150
    sh = tl.where(sh < 0, 0, sh)

    lo = sig >> r        # valid for e in [127,150]
    hi = sig << sh       # valid for e > 150

    mag = tl.where(e < 127, 0, tl.where(e <= 150, lo, hi))
    mag = tl.where(s == 1, -mag, mag)
    return mag.to(tl.int64)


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
    xv_i = _f32_trunc_to_i64(xv)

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
