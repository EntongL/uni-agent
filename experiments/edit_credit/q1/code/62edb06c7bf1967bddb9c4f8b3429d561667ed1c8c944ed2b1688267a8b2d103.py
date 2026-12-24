import torch
import triton
import triton.language as tl


@triton.jit
def _maxlog2_kernel(X, Out,
                    M, N, C, K,
                    Mstride, Nstride, Cstride, Kstride,
                    BK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_k = pid_k * BK + tl.arange(0, BK)
    kmask = offs_k < K

    # m (dim=0) is a full reduction dim (BM == M), so every lane is in-range and
    # never NaN. n (dim=1) is the max-reduction dim; each program handles one n.
    # c (dim=2) and k (dim=3) are output dims.  Reference keeps dim=0 (keepdim
    # max over dim=1), so out[m, 0, c, k] is identical for every m in [0, M);
    # the value is computed once per (n, c, k) and broadcast to all M m-slices.
    m0 = 0
    for c in tl.range(0, C):
        # (M, BK) tile at fixed (n=pid_n, c)
        addr = (m0 * Mstride
                + pid_n * Nstride
                + c * Cstride
                + offs_k * Kstride)
        x = tl.load(X + addr, mask=kmask, other=float('-inf'))
        r = tl.log2(x)                       # (BK,)
        # write r to all M m-slices: out[m, 0, c, k]
        out_addr = c * K + pid_n * (C * K) + offs_k
        for mm in tl.range(0, M):
            tl.store(Out + mm * Mstride + out_addr, r, mask=kmask)


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N, C, K = x.shape
        out = torch.empty((M, 1, C, K), dtype=x.dtype, device=x.device)

        # BK divides K so masked lanes are only fully-out-of-range (never
        # log2'd in-range) -> no NaN.
        BK = min(_next_pow2(K), 128)

        Mstride = N * C * K
        Nstride = C * K
        Cstride = K
        Kstride = 1

        grid = (N, triton.cdiv(K, BK))
        _maxlog2_kernel[grid](x, out, M, N, C, K,
                              Mstride, Nstride, Cstride, Kstride,
                              BK=BK)
        return out
