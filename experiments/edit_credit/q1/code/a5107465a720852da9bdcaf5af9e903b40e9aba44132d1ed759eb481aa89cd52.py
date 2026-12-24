import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(Xp, Op, Cp,
                  S, M, N,
                  CHANNELS: tl.constexpr,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    s1 = M * N
    base = pid * s1

    # --- reduced product (float32) over dim 1, like torch.prod(x, dim=1) ---
    red = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for s in range(S):
        off = base + s * s1 + offs_m[:, None] * N + offs_n[None, :]
        val = tl.load(Xp + off, mask=mask, other=1.0)
        red = red * val

    ooff = offs_m[:, None] * N + offs_n[None, :]
    other = tl.load(Op + ooff, mask=mask, other=0.0)

    # --- full product over dim 1 and dim 2 (float32) ---
    full = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for m in range(M):
        for n in range(N):
            col = tl.zeros((1,), dtype=tl.float32)
            for s in range(S):
                ov = tl.load(Xp + base + s * s1 + m * N + n, mask=(m < M) & (n < N), other=1.0)
                col = col * ov
            full = tl.where((offs_m == m) & (offs_n == n), col, full)

    o32 = other.to(tl.int32, bitcast=True)
    red32 = red.to(tl.int32, bitcast=True)
    full32 = full.to(tl.int32, bitcast=True)

    # IEEE bit-pattern -> int64 cast used by this torch/NPU (float32 -> int64).
    # sign-ext to int64; for finite float32 the low 32 bits equal the raw IEEE
    # pattern, the high 32 bits equal the sign bit.
    red_ieee64 = red32.to(tl.int64)
    o_ieee64 = o32.to(tl.int64)
    full_ieee64 = full32.to(tl.int64)

    xor_ieee = tl.bitwise_xor(red_ieee64, o_ieee64)
    xor_full = tl.bitwise_xor(full_ieee64, o_ieee64)
    raw_xor = tl.bitwise_xor(red32, o32)  # 32-bit raw pattern XOR

    coff = base + offs_m[:, None] * N + offs_n[None, :]
    # channel 0 = IEEE bit32 (int64 int32-sign-ext) XOR -> int32 -> float32
    tl.store(Cp + coff, (xor_ieee.to(tl.int32)).to(tl.float32, bitcast=True), mask=mask)
    # channel 1 = raw 32-bit pattern XOR (hypothesis: int64 XOR == raw pattern)
    tl.store(Cp + s1 + coff, raw_xor.to(tl.float32, bitcast=True), mask=mask)
    # channel 2 = full-dim12-product IEEE bit32 (hypothesis: prod is full reduce)
    tl.store(Cp + 2 * s1 + coff, (xor_full.to(tl.int32)).to(tl.float32, bitcast=True), mask=mask)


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
                            CHANNELS=3, BLOCK_M=BM, BLOCK_N=BN)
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
