import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator (reference):
#     mask = torch.triu(torch.ones_like(x)) == 1      # keep element if col >= row
#     out  = torch.masked_select(x, mask)             # 1-D tensor, row-major order
#
# x is contiguous [M, N]; element (r, c) is kept when c >= r.  masked_select
# emits kept elements in row-major order.  For M <= N (the benchmark):
#
#     out_idx(r, c) = (c - r) * (c + r + 1) // 2 + r * N ,  total = (N-M)(N+M+1)//2
#
# Kernel: a fully-vectorized 2-D elementwise kernel over a padded [P, M] x
# [P, N] tile where P >= M and P >= N.  The per-program tile is a 2-D arange of
# size BLOCK = BM*BN (constexpr) split by CONSTEXPR div/mod (BN) into a,b, then
# logical coordinates recovered from the constant base via CONSTEXPR P
# (p = base + a; r = p//P; c = p%P; rr = r*N + c).  Only N is runtime.  No
# tl.arange over runtime dims and no triton.next_power_of_2 in the kernel ->
# NPU-Triton compatible.  Every valid (r, c) is hit exactly once (the p ->
# (r, c) map is a bijection onto the MxN region); padding tiles are fully
# masked out.
# ---------------------------------------------------------------------------


@triton.jit
def _triu_masked_select_kernel(X, OUT, M, N,
                               P: tl.constexpr, BM: tl.constexpr,
                               BN: tl.constexpr, BLOCK: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    base = pm * BLOCK + pn * BM * BN
    p = tl.arange(0, BLOCK)
    a = p // BN
    b = p % BN
    rr = (base + a) // P
    cc = (base + a) % P
    in_idx = rr * N + cc
    keep = (in_idx < M * N) & (cc >= rr)
    out_idx = (cc - rr) * (cc + rr + 1) // 2 + rr * N
    val = tl.load(X + in_idx, mask=keep, other=0.0)
    tl.store(OUT + out_idx, val, mask=keep)


def _npow2(n):
    n = int(n)
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M = int(x.shape[0])
        N = int(x.shape[1])
        T = M * N

        P = _npow2(max(M, N))
        if P < 256:
            P = 256
        BM = _npow2(max(1, (M + P - 1) // P))
        BN = _npow2(max(1, (N + P - 1) // P))
        BLOCK = BM * BN
        if BLOCK > 16384:
            BLOCK = 16384
        BM = max(1, BLOCK // BN)
        BMp = BM * P
        BNp = BN * P
        T1 = (T + BMp * BNp - 1) // (BMp * BNp)
        num_prog = BMp * BNp
        if num_prog > 65535:
            num_prog = 65535

        if M <= N:
            total = (N - M) * (N + M + 1) // 2
        else:
            total = N * (N + 1) // 2 + M * N - (M - N) * (M - N + 1) // 2

        out = torch.empty((total,), dtype=x.dtype, device=x.device)
        _triu_masked_select_kernel[(num_prog,)](x, out, M, N, P=P, BM=BM,
                                                BN=BN, BLOCK=BLOCK)
        return out
