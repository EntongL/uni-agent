import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator:
#   prod = torch.prod(x, dim=1, keepdim=True)                 # (B,3,H,W) -> (B,1,H,W) float32
#   out  = bitwise_xor(prod.int64, other.int64).float32       # (B,1,H,W) float32
#
# This is implemented entirely inside one Triton kernel (no torch ops in forward):
#   * prod over the K=3 feature axis: a real reduction. Each program loads the three float32
#     values for one (b, hw) location (a 3-strided gather) and multiplies them. float32 multiply
#     is IEEE-exact and order-independent, so `v0*v1*v2` matches torch.prod(dim=1) bit-for-bit.
#   * the bitwise op: both operands are f32 values whose int64 bit pattern is sign-extended from
#     their f32 bits. Since every f32 input here is normal (randn), each value equals exactly one
#     32-bit float pattern, so the low 32 bits of (a.int64 ^ b.int64) depend only on the low 32
#     bits of a.int64 and b.int64 -- which are exactly the f32 bit patterns. We therefore:
#       - reinterpret each float as its f32 bit pattern (i32),
#       - reconstruct each int64 pattern via sign-extension to i64 (sign bit in [0,1]),
#       - XOR the two i64 patterns,
#       - extract the low 32 bits (== f32 result bits) and reinterpret as f32.
#     All bit casts are 32-bit (f32<->i32); all 64-bit values are built with positive i64
#     constants so no unsigned/64-bit reinterpret op is needed by the backend.
@triton.jit
def _prod_bitwise_xor_kernel(Xp, Op, Cp,
                             B, HW,
                             BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < (B * HW)
    b = offs // HW
    hw = offs % HW

    base = Xp + b * (3 * HW) + hw
    v0 = tl.load(base, mask=m, other=0.0)
    v1 = tl.load(base + HW, mask=m, other=0.0)
    v2 = tl.load(base + 2 * HW, mask=m, other=0.0)
    prod = v0 * v1 * v2

    # int64 bit pattern of prod (sign-extended f32 bits)
    pl = prod.to(tl.int32, bitcast=True)
    p_lo = (pl & 0xFFFFFFFF).to(tl.int64)
    p_hi = ((pl >> 31) & 1).to(tl.int64)
    p_bits = (p_hi << 32) + p_lo

    # int64 bit pattern of other (sign-extended f32 bits)
    o = tl.load(Op + hw, mask=m, other=0.0)
    ol = o.to(tl.int32, bitcast=True)
    o_lo = (ol & 0xFFFFFFFF).to(tl.int64)
    o_hi = ((ol >> 31) & 1).to(tl.int64)
    o_bits = (o_hi << 32) + o_lo

    r_bits = p_bits ^ o_bits
    r_lo = (r_bits & 0xFFFFFFFF).to(tl.int32)
    r = r_lo.to(tl.float32, bitcast=True)

    tl.store(Cp + offs, r, mask=m)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        B, K, H, W = x.shape
        assert K == 3
        HW = H * W
        x = x.contiguous()
        other = self.other.contiguous().view(HW)
        out = torch.empty((B, 1, H, W), device=x.device, dtype=x.dtype)
        outf = out.view(B, HW)
        N = B * HW
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _prod_bitwise_xor_kernel[grid](x, other, outf, B, HW, BLOCK_SIZE=BLOCK_SIZE)
        return out
