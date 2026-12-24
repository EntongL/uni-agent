import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(X, Y, PARTIAL,
                    B, M, K, N,
                    BM: tl.constexpr, BK: tl.constexpr):
    # grid = (cdiv(M, BM), B)
    # For a fixed batch b, S[b,m] = sum_n (X[b,m,:] . Y[b,:,n]) = sum_k X[b,m,k] * C[b,k]
    # where C[b,k] = sum_n Y[b,k,n].
    pid_m = tl.program_id(0)
    b = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = tl.arange(0, BK)
    offs_n = tl.arange(0, BK)
    x_ptr = X + (b * M + offs_m)[:, None] * K + offs_k[None, :]
    y_ptr = Y + (b * K + offs_k)[:, None] * N + offs_n[None, :]

    c_acc = tl.zeros((BK,), dtype=X.dtype.element_ty)
    for _ in range(0, tl.cdiv(N, BK)):
        ytile = tl.load(y_ptr)
        c_acc += tl.sum(ytile, axis=1)
        y_ptr += BK

    s_acc = tl.zeros((BM,), dtype=X.dtype.element_ty)
    for _ in range(0, tl.cdiv(K, BK)):
        xtile = tl.load(x_ptr)
        s_acc += tl.sum(xtile * c_acc[None, :], axis=1)
        x_ptr += BK

    tl.store(PARTIAL + (b * M + offs_m), s_acc)


@triton.jit
def _reduce_kernel(PARTIAL, OUT, B, M, BM: tl.constexpr):
    # PARTIAL shape (B, M). Reduce all to a single scalar.
    offs_m = tl.arange(0, BM)
    acc = tl.zeros((BM,), dtype=PARTIAL.dtype.element_ty)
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
        assert K == K2
        dtype = x.dtype
        partial = torch.empty((B, M), device=x.device, dtype=dtype)
        BM = 16
        BK = 16
        grid = (triton.cdiv(M, BM), B)
        _bmm_sum_kernel[grid](x, y, partial, B, M, K, N, BM=BM, BK=BK)
        out = torch.empty((), device=x.device, dtype=dtype)
        _reduce_kernel[(1,)](partial, out, B, M, BM=BM)
        return out
