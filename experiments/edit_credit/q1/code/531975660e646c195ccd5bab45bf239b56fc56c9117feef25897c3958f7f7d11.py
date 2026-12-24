import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(X, Y, PARTIALS, M, K, N,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)
    for kk in range(0, K, BLOCK_K):
        offs_k = kk + tl.arange(0, BLOCK_K)

        # x[b, m, k] -> X + b*M*K + m*K + k   (m rows, k cols)
        xp = X + pid_b * M * K + offs_m[:, None] * K + offs_k[None, :]
        xm = (offs_m[:, None] < M) & (offs_k[None, :] < K)
        xv = tl.load(xp, mask=xm, other=0.0)          # (BLOCK_M, BLOCK_K)

        # y[b, k, n] -> Y + b*K*N + k*N + n   (k rows, n cols)
        yp = Y + pid_b * K * N + offs_k[:, None] * N + offs_n[None, :]
        ym = (offs_k[:, None] < K) & (offs_n[None, :] < N)
        yv = tl.load(yp, mask=ym, other=0.0)          # (BLOCK_K, BLOCK_N)

        # acc[m, n] += sum_k xv[m, k] * yv[k, n]
        prod = xv[:, :, None] * yv[None, :, :]        # (BLOCK_M, BLOCK_K, BLOCK_N)
        acc = acc + tl.sum(prod, 1)

    local_sum = tl.sum(acc)
    num_n = tl.cdiv(N, BLOCK_N)
    out_ptrs = PARTIALS + pid_b * (tl.cdiv(M, BLOCK_M) * num_n) + pid_m * num_n + pid_n
    tl.store(out_ptrs, local_sum)


@triton.jit
def _reduce_final(PARTIALS, OUT, B, num_m, num_n, BLOCK_R: tl.constexpr):
    total = B * num_m * num_n
    offs = tl.arange(0, BLOCK_R)
    mask = offs < total
    vals = tl.load(PARTIALS + offs, mask=mask, other=0.0)
    tl.store(OUT + tl.arange(0, 1), tl.sum(vals))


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
        num_m = M // BM
        num_n = N // BN
        dev = x.device

        partials = torch.empty((B, num_m, num_n), device=dev, dtype=x.dtype)
        grid = (num_m, num_n, B)
        _bmm_sum_kernel[(grid,)](x, y, partials, M, K, N,
                                 BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)

        RBN = _next_pow2(B * num_m * num_n)
        out = torch.empty((1,), device=dev, dtype=x.dtype)
        _reduce_final[(1,)](partials, out, B, num_m, num_n, BLOCK_R=RBN)
        return out
