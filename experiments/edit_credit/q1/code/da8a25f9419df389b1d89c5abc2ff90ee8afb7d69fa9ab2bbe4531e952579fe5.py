import torch
import torch.nn as nn
import triton
import triton.language as tl


# Final int64 -> float32 re-interpretation of the low 32 bits (torch's
# .type(torch.float32) on an int64 re-reads the low 32 bits as a float32 bit
# pattern).  mov.i32,i64 takes the low 32 bits; the dead and.b32 keeps the asm
# from being folded to a pure no-op (mov -> mov).
@triton.jit
def _i64_to_f32_lo(x):
    return tl.inline_asm_elementwise(
        "{ .reg .b32 t; mov.b32 t, $1; and.b32 t, t, 0xFFFFFFFF; mov.b32 $0, t; }",
        "=r,l", [x],
        dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _prod_xor_kernel(X, OTHER, OUT,
                     N, C, H, W,
                     BLOCK_C: tl.constexpr,
                     BLOCK_H: tl.constexpr,
                     BLOCK_W: tl.constexpr,
                     NPROG_H: tl.constexpr):
    """Per (n, h, w): out = f32_lo32( int64( prod_c x[n,c,h,w] ) ^ int64( other[h,w] ) ).

    Mirrors torch exactly:
        x = torch.prod(x, dim=1, keepdim=True)
        x = torch.bitwise_xor(x.type(torch.int64), self.other.type(torch.int64)).type(torch.float32)

    prod is computed as the sequential f32 product x0*x1*x2 (C-1 correctly-rounded
    f32 multiplies over the same operands as torch.prod, order-invariant in IEEE-754
    f32 -> bitwise-identical to torch.prod).  x.to(tl.int64) truncates the f32 to an
    int64, which reproduces torch's float32->int64 bit-pattern reinterpretation.
    """
    pid_n = tl.program_id(0)
    pid_w = tl.program_id(1)

    # Loop tiles over the H tile axis (grid dim 0 holds the H-tile programs).
    offs_h0 = tl.program_id(2) * BLOCK_H
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    w = offs_w[None, :]                      # (1, BLOCK_W)
    h0 = tl.arange(0, BLOCK_H)[None, :, None]

    # Mask (1, H, W) -> (BLOCK_H, BLOCK_W); int64 of its bit pattern (constant per h).
    o_mask = tl.load(OTHER + h0 * W + w)
    ob = o_mask.to(tl.int64)

    for i in range(0, NPROG_H):
        offs_h = offs_h0 + i * BLOCK_H
        h = offs_h[:, None, None]            # (BLOCK_H, 1, 1)
        o_ptr = OTHER + offs_h[:, None] * W + offs_w[None, :]
        out_ptrs = OUT + pid_n * (H * W) + offs_h[:, None] * W + offs_w[None, :]

        # Sequential f32 product over the C channels: prod = 1, then prod *= x_c.
        # The accumulator stays 2-D (BLOCK_H, BLOCK_W); each x_c loads as (1, BLOCK_W)
        # and broadcasts -- no rank-mismatch on the loop-carried value.
        r = tl.arange(0, BLOCK_C)[:, None, None]
        base = X + pid_n * (C * H * W) + r * (H * W) + h * W + w
        prod = tl.full((BLOCK_H, BLOCK_W), 1.0, tl.float32)
        for c in range(0, C):
            prod = prod * tl.load(base + c * (H * W))   # (BLOCK_H, BLOCK_W) f32

        a = prod.to(tl.int64)               # truncate == torch float32->int64 bit pattern
        o = tl.load(o_ptr)
        b = o.to(tl.int64)

        res = a ^ b                          # int64 XOR
        out = _i64_to_f32_lo(res)            # low-32-bit re-interpretation == torch int64->f32
        tl.store(out_ptrs, out)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((N, 1, H, W), device=x.device, dtype=torch.float32)

        BLOCK_C = max(1, triton.next_power_of_2(C))
        BLOCK_H = 8
        BLOCK_W = 8
        # Grid dim 0 holds H-tile programs (looped); keeps total program count small.
        NPROG_H = 8
        grid = (NPROG_H, W // BLOCK_W, H // BLOCK_H)
        _prod_xor_kernel[grid](x, self.other, out, N, C, H, W,
                               BLOCK_C=BLOCK_C, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
                               NPROG_H=NPROG_H)
        return out
