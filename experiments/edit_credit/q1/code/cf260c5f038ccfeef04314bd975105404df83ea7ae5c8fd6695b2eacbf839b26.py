import torch
import triton
import triton.language as tl


@triton.jit
def _maxlog2_kernel(X, Out,
                    M, N, C, K,
                    Mstride, Nstride, Cstride, Kstride,
                    BM: tl.constexpr, BK: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)

    offs_m = tl.arange(0, BM)
    offs_k = pid_k * BK + tl.arange(0, BK)

    # base addr for (m, n, c, k=0)
    base = pid_n * Nstride + pid_c * Cstride
    # (BM, BK) tile: m varies, k varies
    addr = (offs_m[:, None] * Mstride + base + offs_k[None, :] * Kstride)

    mmask = offs_m < M
    kmask = offs_k < K
    mask = mmask[:, None] & kmask[None, :]

    x = tl.load(X + addr, mask=mask, other=float('-inf'))
    # max over m (dim=1 of input) -> (BK,)
    x = tl.max(x, axis=0)
    r = tl.log2(x)

    # out (m=0, c, n, k) contiguous shape (M,1,C,K): c-stride K, n-stride C*K, k-stride 1
    out_addr = (pid_c * K + pid_n * (C * K) + offs_k)
    tl.store(Out + out_addr, r, mask=kmask)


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
        BK = min(_next_pow2(K), 64)

        Mstride = N * C * K
        Nstride = C * K
        Cstride = K
        Kstride = 1

        grid = (C, N, triton.cdiv(K, BK))
        _maxlog2_kernel[grid](x, out, M, N, C, K,
                              Mstride, Nstride, Cstride, Kstride,
                              BM=BM, BK=BK)
        return out
