import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(X, Y, PARTIAL,
                    B, M, K, N,
                    BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    # grid = (cdiv(M, BM), B)
    # total = sum_{b,m,n} (X[b,m,:] . Y[b,:,n]) = sum_{b,m,k} X[b,m,k] * R[b,k]
    # where R[b,k] = sum_n Y[b,k,n] (row-sum of Y over its last dim n).
    # S[b,m] = sum_k X[b,m,k] * R[b,k].  Innermost dot accumulated in float64.
    pid_m = tl.program_id(0)
    b = tl.program_id(1)
    offs_k = tl.arange(0, BK)
    offs_n = tl.arange(0, BN)
    y_ptr = Y + (b * K + offs_k)[:, None] * N + offs_n[None, :]

    r_acc = tl.zeros((BK,), dtype=tl.float64)
    for _ in range(0, tl.cdiv(N, BN)):
        ytile = tl.load(y_ptr)          # (BK, BN)  [k, n]
        r_acc += tl.sum(ytile.to(tl.float64), axis=1)
        y_ptr += BN

    offs_m = pid_m * BM + tl.arange(0, BM)
    x_ptr = X + (b * M + offs_m)[:, None] * K + offs_k[None, :]
    s_acc = tl.zeros((BM,), dtype=tl.float64)
    for _ in range(0, tl.cdiv(K, BK)):
        xtile = tl.load(x_ptr)          # (BM, BK)  [m, k]
        s_acc += tl.sum(xtile.to(tl.float64) * r_acc[None, :], axis=1)
        x_ptr += BK

    tl.store(PARTIAL + (b * M + offs_m), s_acc)


@triton.jit
def _reduce_kernel(PARTIAL, OUT, B, M, BM: tl.constexpr):
    # PARTIAL shape (B, M) float64. Reduce all to a single float64 scalar.
    offs_m = tl.arange(0, BM)
    acc = tl.zeros((BM,), dtype=tl.float64)
    for i in range(0, M):
        for b in range(0, B):
            acc += tl.load(PARTIAL + b * M + i + offs_m)
    tl.store(OUT, tl.sum(acc, axis=0))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        partial = torch.empty((B, M), device=x.device, dtype=torch.float64)
        BM = 16
        BK = 16
        BN = 16
        grid = (triton.cdiv(M, BM), B)
        _bmm_sum_kernel[grid](x, y, partial, B, M, K, N, BM=BM, BK=BK, BN=BN)
        out = torch.empty((), device=x.device, dtype=torch.float64)
        _reduce_kernel[(1,)](partial, out, B, M, BM=BM)
        return out
