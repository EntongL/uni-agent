import torch
import triton
import triton.language as tl


@triton.jit
def _maxlog2_kernel(X, Out,
                    M, N, C, K,
                    Mstride, Nstride, Cstride, Kstride,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_k = pid_k * BK + tl.arange(0, BK)

    # 3D index tensor: (BM, BN, BK)
    addr = (offs_m[:, None, None] * Mstride
            + offs_n[None, :, None] * Nstride
            + pid_c * Cstride
            + offs_k[None, None, :] * Kstride)

    mask = (offs_m[:, None, None] < M
            & (offs_n[None, :, None] < N)
            & (offs_k[None, None, :] < K))

    ptrs = X + addr
    x = tl.load(ptrs, mask=mask, other=float('-inf'))

    # max over n (dim=1) -> (BM, BK)
    x = tl.max(x, axis=1)

    # log2
    r = tl.log2(x)

    # out (m, c, k) contiguous layout of shape (M,1,C,K): m-stride C*K, c-stride K, k-stride 1
    k_off = pid_k * BK + tl.arange(0, BK)
    out_addr = (offs_m[:, None] * (C * K)
                + pid_c * K
                + k_off[None, :])
    out_mask = (offs_m[:, None] < M) & (k_off[None, :] < K)
    tl.store(Out + out_addr, r, mask=out_mask)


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

        BM = min(_next_pow2(M), 64)
        BN = min(_next_pow2(N), 64)
        BK = min(_next_pow2(K), 64)

        Mstride = N * C * K
        Nstride = C * K
        Cstride = K
        Kstride = 1

        grid = (C, triton.cdiv(K, BK))
        _maxlog2_kernel[grid](x, out, M, N, C, K,
                              Mstride, Nstride, Cstride, Kstride,
                              BM=BM, BN=BN, BK=BK)
        return out
