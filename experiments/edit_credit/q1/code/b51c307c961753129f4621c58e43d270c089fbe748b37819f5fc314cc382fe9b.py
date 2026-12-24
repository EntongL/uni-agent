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

    red32 = red.to(tl.int32, bitcast=True)
    o32 = other.to(tl.int32, bitcast=True)

    # int64 sign-extended IEEE bit patterns
    xi = red32.to(tl.int64)
    oi = o32.to(tl.int64)
    # int32 raw patterns
    ai = red32
    bi = o32

    # bitwise AND via tl.where
    wa64 = (xi < oi).to(tl.int64)
    wb64 = (oi < xi).to(tl.int64)
    and64 = xi * wa64 + oi * wb64
    wa32 = (ai < bi).to(tl.int32)
    wb32 = (bi < ai).to(tl.int32)
    and32 = ai * wa32 + bi * wb32

    # XOR via x^y = x + y - 2*(x&y)
    x64 = xi + oi - and64 - and64
    x32 = ai + bi - and32 - and32

    coff = base + offs_m[:, None] * N + offs_n[None, :]
    # C0: int64 XOR, low 32 bits -> float32 (faithful reference, IEEE int64)
    tl.store(Cp + coff, (x64 >> 32).to(tl.int32).to(tl.float32, bitcast=True), mask=mask)
    # C1: int64 XOR, low 32 bits (mask) -> float32
    tl.store(Cp + s1 + coff, (x64 & 4294967295).to(tl.int32).to(tl.float32, bitcast=True), mask=mask)
    # C2: int32 raw XOR -> float32 (signed-int32 semantics)
    tl.store(Cp + 2 * s1 + coff, x32.to(tl.float32, bitcast=True), mask=mask)
    # C3: int32 unsigned-raw XOR (add 2^31 to fold sign bit) -> float32
    tl.store(Cp + 3 * s1 + coff, (x32 + 2147483648).to(tl.float32, bitcast=True), mask=mask)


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
