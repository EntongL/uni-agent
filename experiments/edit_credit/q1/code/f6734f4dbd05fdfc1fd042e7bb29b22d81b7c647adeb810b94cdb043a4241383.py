import torch
import triton
import triton.language as tl


def _pow2(x):
    p = 1
    while p < int(x):
        p *= 2
    return p


@triton.jit
def _bmm_sum_kernel(
    X, Y, OUT,
    M, N, K,
    MB: tl.constexpr, NB: tl.constexpr, KB: tl.constexpr,
    NK: tl.constexpr, NKI: tl.constexpr, NN: tl.constexpr,
):
    b = tl.program_id(0)

    offs_m = tl.arange(0, MB)
    offs_n = tl.arange(0, NB)
    offs_k = tl.arange(0, KB)

    # --- per-batch bmm (tl.dot) partials, then sum the C[b] tile to a scalar ---
    acc = tl.zeros((MB, NB), dtype=tl.float32)
    for kk in range(NK):
        a = tl.load(X + (b * M + offs_m)[:, None] * K + (kk * KB + offs_k)[None, :])
        bm = tl.load(Y + (b * K + kk * KB + offs_k)[:, None] * N + offs_n[None, :])
        acc += tl.dot(a, bm)
    part = tl.sum(acc)  # scalar

    # --- full per-element bmm via tl.dot, sum each [m,n] dot-product vector to a scalar ---
    tot = tl.zeros((MB, NB), dtype=tl.float32)
    for bloop in range(NK):
        kk2 = bloop * NKI + tl.arange(0, NKI)
        xa = tl.load(X + (b * M + offs_m)[:, None] * K + kk2[None, :])
        for nloop in range(NN):
            mm = nloop * NB + tl.arange(0, NB)
            yb = tl.load(Y + (b * K + kk2)[:, None] * N + mm[None, :])
            prod = tl.dot(xa, yb)  # [MB,NB] == x[m,kk2]*y[kk2,n]
            colsum = tl.sum(prod, axis=0)[:, None]  # [MB,1]
            tot += prod * colsum
    part2 = tl.sum(tot)  # scalar

    tl.store(OUT, (part + part2).to(OUT.dtype.element_ty))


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
        NK = (K + KB - 1) // KB
        NKI = (NK + 15) // 16
        NN = (N + NB - 1) // NB

        out = torch.empty((), device=x.device, dtype=x.dtype)
        _bmm_sum_kernel[(B,)](
            x, y, out, M, N, K,
            MB=MB, NB=NB, KB=KB, NK=NK, NKI=NKI, NN=NN,
        )
        return out
