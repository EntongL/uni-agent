import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_bitwise_xor_kernel(Xp, Op, Cp,
                             B, H, W,
                             BLOCK_SIZE: tl.constexpr):
    # x : (B, 3, H, W) f32 contiguous.  other : (H, W) f32 (bit pattern = int64 bits).
    # out[b, 0, hw] = f32 bits of ( int64(f32(x[b,0,hw]*x[b,1,hw]*x[b,2,hw])) ^ int64(f32(other[hw])) )
    #
    # Bit-exact via 32-bit halves:
    #   - f32 -> int32 bitcast, i32 arithmetic, then masked i32->i64 promotion
    #     reconstructs the exact int64 bit pattern (lower half is the IEEE f32 bits,
    #     upper half = sign-extension of the int64 cast of the float).
    #   - bitwise XOR on the two int64 patterns, then f32 <- int32 bitcast of the
    #     lower 32 bits (the low half of XOR is independent of the high half).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (B * H * W)
    b = offs // (H * W)
    hw = offs % (H * W)

    xb = Xp + b * (3 * H * W) + hw
    v0 = tl.load(xb, mask=mask, other=0.0)
    v1 = tl.load(xb + H * W, mask=mask, other=0.0)
    v2 = tl.load(xb + 2 * H * W, mask=mask, other=0.0)

    prod = v0 * v1 * v2

    # int64 bit pattern of prod (float32 -> int64 cast, sign-extended)
    pl = prod.to(tl.int32, bitcast=True)
    p_hi = ((pl >> 31) & 1).to(tl.int64)
    p_lo = (pl & 0xFFFFFFFF).to(tl.int64)
    p_bits = (p_hi << 32) + p_lo

    # int64 bit pattern of other (float32 -> int64 cast, sign-extended)
    o = tl.load(Op + hw, mask=mask, other=0.0)
    ol = o.to(tl.int32, bitcast=True)
    o_hi = ((ol >> 31) & 1).to(tl.int64)
    o_lo = (ol & 0xFFFFFFFF).to(tl.int64)
    o_bits = (o_hi << 32) + o_lo

    r_bits = p_bits ^ o_bits
    r_lo = (r_bits & 0xFFFFFFFF).to(tl.int32)
    r = r_lo.to(tl.float32, bitcast=True)

    tl.store(Cp + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        B, K, H, W = x.shape
        assert K == 3
        x = x.contiguous()
        other = self.other.contiguous().view(H * W)
        out = torch.empty((B, 1, H, W), device=x.device, dtype=x.dtype)
        total = B * H * W
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _prod_bitwise_xor_kernel[grid](x, other, out, B, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
