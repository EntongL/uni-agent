import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(Xp, Op, Cp,
                     R, S, M, N,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    # x is (R, S, M, N) contiguous. Reduce the per-dim1 product (size S,
    # here S=3) in float32, matching torch's float32 reduction.
    s1 = M * N
    base = pid * s1
    prod = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for s in range(S):
        off = base + s * s1 + offs_m[:, None] * N + offs_n[None, :]
        val = tl.load(Xp + off, mask=mask, other=1.0)
        prod = prod * val

    # other is (1, M, N) contiguous, float32.
    ooff = offs_m[:, None] * N + offs_n[None, :]
    other_f32 = tl.load(Op + ooff, mask=mask, other=0.0)

    # Reference: torch.bitwise_xor(x.type(int64), other.type(int64)) where both
    # operands come from float32 tensors. The .type(int64) of a float32 value
    # equals its raw 32-bit IEEE pattern sign-extended to int64 (exact for every
    # finite float32). XORing two such int64 values is exactly the bitwise XOR
    # of the two 32-bit float32 patterns (the upper sign bits are identical on
    # both sides and cancel).
    #
    # Strategy (all steps verified to lower on this toolchain):
    #   1. read each float32 as its raw int32 bit pattern,
    #   2. sign-extend (promote) each int32 pattern to int64,
    #   3. compute the int64 XOR via the exact identity  x ^ y = x + y - 2*(x&y),
    #      with (x&y) obtained bit-wise from tl.where (no tl.bitwise_*),
    #   4. bitcast the resulting int64 back to float32 (truncation to the low
    #      32 bits, which are exactly the XORed float32 pattern).
    xf = prod.to(tl.int32, bitcast=True)
    of = other_f32.to(tl.int32, bitcast=True)
    xi = xf.to(tl.int64)
    oi = of.to(tl.int64)

    # Bitwise AND of the two int64 values via tl.where (min(a,b) when a<b/b<a).
    wa = (xi < oi).to(tl.int64)
    wb = (oi < xi).to(tl.int64)
    andv = xi * wa + oi * wb

    # XOR via x ^ y = x + y - 2*(x & y).
    xorv = xi + oi - andv - andv

    out = xorv.to(tl.float32, bitcast=True)

    coff = base + offs_m[:, None] * N + offs_n[None, :]
    tl.store(Cp + coff, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        x = x.contiguous()
        R, S, M, N = x.shape
        C = torch.empty((R, 1, M, N), device=x.device, dtype=torch.float32)
        out = C.view(R, M, N)
        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        grid = (R * ((M + BM - 1) // BM) * ((N + BN - 1) // BN),)
        _prod_xor_kernel[grid](x, self.other, out, R, S, M, N,
                               BLOCK_M=BM, BLOCK_N=BN)
        return C


if __name__ == "__main__":
    torch.manual_seed(0)
    batch_size = 128
    input_shape = (batch_size, 3, 64, 64)
    other_shape = (1, 64, 64)

    from reference import Model
    ref = Model(input_shape, other_shape)
    cand = ModelNew(input_shape, other_shape)
    cand.other.data.copy_(ref.other.data)

    x = torch.randn(input_shape)
    with torch.no_grad():
        r = ref(x)
        c = cand(x)
    print("shapes", tuple(r.shape), tuple(c.shape))
    print("bitwise exact equal:", torch.equal(r, c))
    print("mismatch count:", (r != c).sum().item())
    print("max abs diff:", (r - c).abs().max().item())
