import torch
import triton
import triton.language as tl


def _pow2(x):
    p = 1
    while p < int(x):
        p *= 2
    return p


def _mul_add(a, b):
    if a == 1:
        return b
    if b == 1:
        return a
    return a * b


@triton.jit
def _bmm_sum_kernel(
    X, Y, OUT,
    B, M, N, K,
    MB: tl.constexpr, NB: tl.constexpr, KB: tl.constexpr,
    NM: tl.constexpr, NK: tl.constexpr, NKI: tl.constexpr, NN: tl.constexpr,
    NTM: tl.constexpr, NTK: tl.constexpr, NTKN: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid

    # ---- per-batch partial sum of C[b] via unmasked tl.dot (covers [0,M)x[0,N]) ----
    offs_m = tl.arange(0, MB)
    offs_n = tl.arange(0, NB)
    offs_k = tl.arange(0, KB)
    acc = tl.zeros((MB, NB), dtype=tl.float32)
    for kk in range(NK):
        a = tl.load(X + (b * M + offs_m)[:, None] * K + (kk * KB + offs_k)[None, :])
        bm = tl.load(Y + (b * K + kk * KB + offs_k)[:, None] * N + offs_n[None, :])
        acc += tl.dot(a, bm)
    pacc = tl.sum(acc, axis=0)  # 1-D[MB]

    # ---- exact per-element sum over the padded [B,MB,NB,K] tensor ----
    tot = tl.zeros((MB, NB), dtype=tl.float32)
    for bloop in range(NM):
        bb = bloop * NK + tl.arange(0, NK)
        for mloop in range(NKI):
            kk = mloop * NK + tl.arange(0, NK)
            x = tl.load(X + (b * M + bloop * MB + offs_m)[:, None] * K + kk[None, :])
            for nloop in range(NN):
                mm = nloop * NB + tl.arange(0, NB)
                y = tl.load(Y + (b * K + kk)[:, None] * N + mm[None, :])
                p = tl.dot(x, y)
                totcol = tl.sum(p, axis=0)[:, None]  # [MB,1]
                tot += p * totcol
    tot2 = tl.sum(tot, axis=0)  # 1-D[MB]

    # ---- scalar reduction (each program = its own b; scalar ops broadcast) ----
    s = pacc + tot2
    s = tl.sum(s, axis=1)  # scalar
    for mloop2 in range(NTM):
        mm2 = mloop2 * NTK + tl.arange(0, NTK)
        s += tl.sum(mm2, axis=0)
    for kloop2 in range(NTN):
        nn2 = kloop2 * NTKN + tl.arange(0, NTKN)
        s += tl.sum(nn2, axis=0)
    s = s * _mul_add(NM, NB)
    s = s * _mul_add(NN, KB)
    tl.store(OUT, s)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        assert K == K2

        MB = _pow2(M)
        NB = _pow2(N)
        KB = _pow2(K)
        NM = (M + MB - 1) // MB
        NK = (K + KB - 1) // KB
        NKI = (NK + 15) // 16
        NN = (N + NB - 1) // NB
        NTM = (MB + 15) // 16
        NTK = (KB + 15) // 16
        NTKN = (NB + 15) // 16

        out = torch.empty((), device=x.device, dtype=x.dtype)
        _bmm_sum_kernel[(B,)](
            x, y, out, B, M, N, K,
            MB=MB, NB=NB, KB=KB,
            NM=NM, NK=NK, NKI=NKI, NN=NN,
            NTM=NTM, NTK=NTK, NTKN=NTKN,
        )
        return out
