import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(X, Y, OUT, B, M, K, N,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                    BLOCK_B: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    b_mask = tl.arange(0, BLOCK_B) < B
    m_mask = (offs_m[:, None] < M) & b_mask[None, :]
    n_mask = (offs_n[:, None] < N) & b_mask[None, :]

    total = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)
    for kk in range(0, K, BLOCK_K):
        offs_k = kk + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        xmask = m_mask & (k_mask[None, :, None] & b_mask[None, :, None])
        xptr = X + b_mask[None, :, None] * M * K + offs_m[:, None, None] * K + offs_k[None, None, :]
        xv = tl.load(xptr, mask=xmask, other=0.0)            # (BM, B, BK)
        ymask = n_mask & (k_mask[None, :, None] & b_mask[None, :, None])
        yptr = Y + b_mask[None, :, None] * K * N + offs_k[None, :, None] * N + offs_n[:, None, None]
        yv = tl.load(yptr, mask=ymask, other=0.0)            # (BN, B, BK)
        prod = xv[:, None, :, :] * yv[None, :, :, :]         # (BM, BN, B, BK)
        total = total + tl.sum(tl.sum(prod, 3), 2)

    tl.store(OUT + pid_m * tl.cdiv(N, BLOCK_N) + pid_n, tl.sum(total))


def _next_pow2(x):
    r = 1
    while r < x:
        r *= 2
    return r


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
        BB = _next_pow2(B)
        num_m = M // BM
        num_n = N // BN
        dev = x.device

        out = torch.empty((1,), device=dev, dtype=x.dtype)
        _bmm_sum_kernel[(num_m, num_n)](x, y, out, B, M, K, N,
                                        BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, BLOCK_B=BB)
        return out
