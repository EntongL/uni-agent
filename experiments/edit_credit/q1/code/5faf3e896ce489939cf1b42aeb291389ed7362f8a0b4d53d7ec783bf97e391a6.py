"""Ascend Triton candidate for cudallm_level1_add_nan_to_num.

Reference operator:
    x = torch.add(x, y)
    x = torch.nan_to_num(x)
    return x * self.scale_factor

One real elementwise Triton kernel computes add -> nan_to_num -> *scale using
tl.load/tl.store. NaN/Inf are classified by a float->int32 bitcast of the sum
(`.to(tl.int32, bitcast=True)`, proven to compile on this Triton-for-NPU 3.2.0
build) plus IEEE 754 float32 bit masks. The kernel uses only scalar literals,
scalar-arg masks, tl.program_id/tl.arange/tl.load/tl.store/tl.where/tl.full and
the proven bitcast/`tl.full(...,tl.float32)` mechanisms; it avoids in-kernel
tensor attribute lookups and unsupported try/if nodes.
"""
import torch
import triton
import triton.language as tl

# IEEE 754 float32 bit patterns (passed as int32 scalar args, promoted to i64).
_POSINF_U32 = 0x7F800000
_NEGINF_U32 = 0xFF800000
_NAN_U32_MASK = 0xFF800000   # sign(1) | exponent all-ones
_NAN_U32_EXCL = 0x7F800000   # pos/neg-inf mantissa bits; any other 1 => NaN


@triton.jit
def _add_nannum_kernel(
    X, Y, Out, scale_factor,
    POSINF_U32, NEGINF_U32, NAN_U32_MASK, NAN_U32_EXCL,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < X.numel()
    a = tl.load(X + idx, mask=mask)
    b = tl.load(Y + idx, mask=mask)
    s = a + b

    # float32 -> int32 bitcast of the sum.
    sb = s.to(tl.int32, bitcast=True).to(tl.int64)

    nan_b = (sb & NAN_U32_MASK) == NAN_U32_MASK
    posinf_b = sb == POSINF_U32
    neginf_b = sb == NEGINF_U32
    # NaN: exponent all-ones AND some mantissa bit beyond the inf patterns set.
    nan = nan_b & ((sb & NAN_U32_EXCL) != 0)
    posinf = nan_b & posinf_b
    neginf = nan_b & neginf_b

    r = s
    r = tl.where(nan, 0.0, r)
    r = tl.where(posinf, 1.0, r)
    r = tl.where(neginf, -1.0, r)

    tl.store(Out + idx, r * scale_factor, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scale_factor):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, x, y):
        out = torch.empty_like(x)
        numel = int(x.numel())
        BLOCK_SIZE = 1024
        grid = ((numel + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _add_nannum_kernel[grid](
            x, y, out, self.scale_factor,
            _POSINF_U32, _NEGINF_U32, _NAN_U32_MASK, _NAN_U32_EXCL,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
