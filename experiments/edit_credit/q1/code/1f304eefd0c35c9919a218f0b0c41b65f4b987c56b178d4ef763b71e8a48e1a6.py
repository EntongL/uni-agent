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
    NM: tl.constexpr, NN: tl.constexpr, NK: tl.constexpr,
):
    b = tl.program_id(0)

    offs_m = tl.arange(0, MB)
    offs_n = tl.arange(0, NB)
    offs_k = tl.arange(0, KB)
    acc = tl.zeros((MB, NB), dtype=tl.float32)

    for i in range(NM):
        mi = i * MB + offs_m
        for j in range(NN):
            nj = j * NB + offs_n
            for k in range(NK):
                ki = k * KB + offs_k
                xa = tl.load(X + (b * M + mi)[:, None] * K + ki[None, :],
                             mask=(mi < M)[:, None], other=0.0)
                yb = tl.load(Y + (b * K + ki)[:, None] * N + nj[None, :],
                             mask=(ki < K)[:, None] & (nj < N)[None, :], other=0.0)
                acc += xa * yb

    s = tl.sum(acc, axis=0)
    s = tl.sum(s, axis=0)
    tl.store(OUT, s.to(OUT.dtype.element_ty))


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
        NN = (N + NB - 1) // NB
        NK = (K + KB - 1) // KB

        out = torch.empty((), device=x.device, dtype=x.dtype)
        _bmm_sum_kernel[(B,)](
            x, y, out, M, N, K,
            MB=MB, NB=NB, KB=KB, NM=NM, NN=NN, NK=NK,
        )
        return out
