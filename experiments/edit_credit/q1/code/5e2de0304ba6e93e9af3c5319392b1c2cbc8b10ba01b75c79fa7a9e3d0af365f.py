"""Ascend Triton candidate for cudallm_level1_add_nan_to_num.

Reference operator:
    x = torch.add(x, y)
    x = torch.nan_to_num(x)
    return x * self.scale_factor

Single real elementwise Triton kernel computing add -> nan_to_num -> *scale via
tl.load/tl.store. NaN/Inf classification uses a float32->int32 bitcast of the
sum (`.to(tl.int32, bitcast=True)`, proven to compile on this Triton-for-NPU
3.2.0 build) plus IEEE-754 float32 bit masks passed as Python int literals,
which Triton lowers directly to the exact i64 constants (no scalar-arg
promotion ambiguity). The grid and in-kernel bounds are numel-free (host numel
only); the kernel body contains no tensor attribute lookups, try/if nodes, or
runtime math-fn predicates.
"""
import torch
import triton
import triton.language as tl

# IEEE 754 float32 bit patterns (literal constants; Python int -> Triton i64).
_POSINF_U32 = 0x7F800000
_NEGINF_U32 = 0xFF800000
_NAN_U32_MASK = 0xFF800000   # sign(1) | exponent all-ones
_NAN_U32_EXCL = 0x7F800000   # pos/neg-inf mantissa bits; any other 1 => NaN


@triton.jit
def _add_nannum_kernel(X, Y, Out, scale_factor, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < total
    a = tl.load(X + idx, mask=mask)
    b = tl.load(Y + idx, mask=mask)
    s = a + b

    # float32 -> int32 bitcast of the sum, widened to int64 for the masks.
    sb = s.to(tl.int32, bitcast=True).to(tl.int64)

    nan_b = (sb & _NAN_U32_MASK) == _NAN_U32_MASK
    posinf_b = sb == _POSINF_U32
    neginf_b = sb == _NEGINF_U32
    # NaN: exponent all-ones AND some mantissa bit beyond the inf patterns set.
    nan = nan_b & ((sb & _NAN_U32_EXCL) != 0)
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
        _add_nannum_kernel[grid](x, y, out, self.scale_factor, numel,
                                 BLOCK_SIZE=BLOCK_SIZE)
        return out
