import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(Xp, Op, Cp,
                  S, M, N,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    s1 = M * N
    base = pid * s1

    # reduced product (float32) over dim 1, like torch.prod(x, dim=1)
    red = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for s in range(S):
        off = base + s * s1 + offs_m[:, None] * N + offs_n[None, :]
        val = tl.load(Xp + off, mask=mask, other=1.0)
        red = red * val

    ooff = offs_m[:, None] * N + offs_n[None, :]
    other = tl.load(Op + ooff, mask=mask, other=0.0)

    o32 = other.to(tl.int32, bitcast=True)
    red32 = red.to(tl.int32, bitcast=True)

    # IEEE bit-pattern -> int64 cast used by this torch/NPU (float32 -> int64):
    # sign-extend the raw 32-bit IEEE pattern to 64 bits.  For finite float32 the
    # low 32 bits equal the raw pattern and the high 32 bits equal the sign bit.
    red_ieee64 = red32.to(tl.int64)
    o_ieee64 = o32.to(tl.int64)

    xor_ieee = red_ieee64.bitwise_xor(o_ieee64)   # int64 (faithful reference)
    xor_raw = red32.bitwise_xor(o32)              # int32 (raw pattern hypothesis)

    coff = base + offs_m[:, None] * N + offs_n[None, :]
    # channel 0 = IEEE int64 XOR, low 32 -> float32 (bitcast)
    tl.store(Cp + coff, (xor_ieee.to(tl.int32)).to(tl.float32, bitcast=True), mask=mask)
    # channel 1 = raw int32 pattern XOR -> float32 (bitcast)
    tl.store(Cp + s1 + coff, xor_raw.to(tl.float32, bitcast=True), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        x = x.contiguous()
        R, S, M, N = x.shape
        C = torch.empty((R, 1, M, N), device=x.device, dtype=torch.float32)
        out = C.view(R, M, N)
        s1 = M * N
        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        grid = (R * ((M + BM - 1) // BM) * ((N + BN - 1) // BN),)
        _probe_kernel[grid](x, self.other, out, S, M, N,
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
