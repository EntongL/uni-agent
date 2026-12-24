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

    # Reference does x.type(torch.int64) on a float32 tensor: the value is
    # converted to an integer via the float32 -> int64 conversion (the
    # 24-bit mantissa always fits int64, so it is exact). Reproduce the exact
    # float32 bit pattern by reading the raw bits of the float32 value and
    # widening to int64 (two's-complement sign extension), i.e. a bitcast.
    xbits = prod.to(tl.int32, bitcast=True).to(tl.int64)

    # other is (1, M, N) contiguous, float32. Its reference int64 value is the
    # raw float32 bit pattern widened to int64. Load as int32 -> int64.
    ooff = offs_m[:, None] * N + offs_n[None, :]
    obits = tl.load(Op + ooff, mask=mask, other=0).to(tl.int64)

    # tl.bitwise_xor is unavailable in this build; compute XOR via
    # a ^ b = (a + b) - 2*(a & b) in int64. a+b and a&b are exact, and the
    # subtraction cannot overflow (each carry cancels exactly).
    andb = tl.bitwise_and(xbits, obits)
    res = (xbits + obits) - andb - andb
    out = res.to(tl.float32, bitcast=True)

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
