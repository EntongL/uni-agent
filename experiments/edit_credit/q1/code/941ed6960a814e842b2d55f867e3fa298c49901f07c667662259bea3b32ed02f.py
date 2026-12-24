import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(X, Y, OUT, B, M, K, N,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_ok = offs_m < M
    n_ok = offs_n < N
    k_ok = offs_k < K

    total = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)
    for bb in range(0, B):
        # Xb[b, m, k] row-major: row m is K contiguous floats
        xrow = tl.load(X + bb * M * K + offs_m[:, None] * K + offs_k[None, :],
                       mask=(m_ok[:, None] & k_ok[None, :]), other=0.0)   # (BM, BK)
        # Yb[b, k, n] row-major: row k is N contiguous floats
        yrow = tl.load(Y + bb * K * N + offs_k[:, None] * N + offs_n[None, :],
                       mask=(k_ok[:, None] & n_ok[None, :]), other=0.0)   # (BK, BN)
        prod = xrow[:, :, None] * yrow[None, :, :]      # (BM, BK, BN)
        total = total + tl.sum(prod, 1)

    tl.store(OUT + pid_m * tl.cdiv(N, BLOCK_N) + pid_n, tl.sum(total))


def _next_pow2(x):
    r = 1
    while r < x:
        r *= 2
    return r


def _cdiv(a, b):
    return (a + b - 1) // b


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        assert K == K2

        BM = _next_pow2(M)
        BN = _next_pow2(N)
        BK = _next_pow2(K)
        num_m = _cdiv(M, BM)
        num_n = _cdiv(N, BN)
        dev = x.device

        out = torch.empty((1,), device=dev, dtype=x.dtype)
        _bmm_sum_kernel[(num_m, num_n)](x, y, out, B, M, K, N,
                                        BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
        return out
