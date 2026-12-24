import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _f32_trunc_to_i64(v):
    # float32 -> int64 truncation toward zero.
    # The Ascend BiSheng backend miscompiles a direct float32->int64 value cast
    # (it reinterprets the bits as float64).  We therefore truncate to a
    # float32 integer value first, then do a float32->int32 value cast (which
    # the backend supports), then widen int32->int64.  randn magnitudes are far
    # below 2^31 so the int32 stage never overflows.
    #
    # truncation toward zero: sign * floor(|v|)
    av = tl.abs(v)
    iv = tl.floor(av)          # integer-valued float32, 0 <= iv < 2^31
    iv_i32 = iv.to(tl.int32)   # float32 -> int32 value cast (supported)
    sgn = tl.where(v < 0, -1, 1)
    return (iv_i32 * sgn).to(tl.int64)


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
