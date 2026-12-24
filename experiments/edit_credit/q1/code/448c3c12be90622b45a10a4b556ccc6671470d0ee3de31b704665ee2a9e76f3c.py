import torch
import triton
import triton.language as tl


@triton.jit
def _maxlog2_kernel(X, Out,
                    M, N, C, K,
                    Mstride, Nstride, Cstride, Kstride,
                    BN: tl.constexpr, BK: tl.constexpr,
                    BM: tl.constexpr, BC: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)

    offs_c = pid_c * BC + tl.arange(0, BC)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = pid_k * BK + tl.arange(0, BK)
    offs_m = tl.arange(0, BM)

    cmask = offs_c < C
    nmask = offs_n < N
    kmask = offs_k < K
    out_mask = cmask[:, None, None] & nmask[None, :, None] & kmask[None, None, :]

    NEG = float('-inf')
    acc = tl.full((BC, BN, BK), NEG, dtype=tl.float32)

    # reduce over m (dim=1 of input) in a scalar loop, accumulating elementwise max
    for m in tl.range(0, M):
        addr = (m * Mstride
                + offs_c[:, None, None] * Cstride
                + offs_n[None, :, None] * Nstride
                + offs_k[None, None, :] * Kstride)
        mask = cmask[:, None, None] & nmask[None, :, None] & kmask[None, None, :]
        x = tl.load(X + addr, mask=mask, other=NEG)
        acc = tl.maximum(acc, x)

    r = tl.log2(acc)

    # out (m=0, c, n, k) contiguous shape (M,1,C,K): c-stride K, n-stride C*K, k-stride 1
    out_addr = (offs_c[:, None, None] * K
                + offs_n[None, :, None] * (C * K)
                + offs_k[None, None, :] * 1)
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

        BM = min(_next_pow2(M), 16)
        BC = min(_next_pow2(C), 8)
        BN = min(_next_pow2(N), 8)
        BK = min(_next_pow2(K), 8)

        Mstride = N * C * K
        Nstride = C * K
        Cstride = K
        Kstride = 1

        grid = (triton.cdiv(C, BC), triton.cdiv(N, BN), triton.cdiv(K, BK))
        _maxlog2_kernel[grid](x, out, M, N, C, K,
                              Mstride, Nstride, Cstride, Kstride,
                              BN=BN, BK=BK, BM=BM, BC=BC)
        return out
