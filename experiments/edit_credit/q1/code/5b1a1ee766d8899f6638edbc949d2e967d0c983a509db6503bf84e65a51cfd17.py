import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_sort_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                             M, N, K,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                             N_SORT: tl.constexpr):
    """y[m, n] = tanh( sum_k x[m, k] * w[n, k] + b[n] ).

    x is (M, K) row-major, w is the nn.Linear weight (N, K) row-major,
    b is (N,).  out is (M, N_SORT) with N_SORT a power of two >= N.
    The matmul is a masked outer-product accumulation in fp32 (no tl.dot),
    so it stays numerically stable for the small feature sizes used here.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        km = (offs_k + k) < K
        a = tl.load(x_ptr + offs_m[:, None] * K + (offs_k + k)[None, :],
                    mask=mask_m[:, None] & km[None, :], other=0.0).to(tl.float32)
        b = tl.load(w_ptr + offs_n[None, :] * K + (offs_k + k)[:, None],
                    mask=mask_n[None, :] & km[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(a[:, :, None] * b[None, :, :], axis=1)

    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]
    acc = tl.math.tanh(acc)

    tl.store(out_ptr + offs_m[:, None] * N_SORT + offs_n[None, :], acc,
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _sort_bitonic_kernel(x_ptr, out_ptr, M,
                         N_SORT: tl.constexpr, LOGN: tl.constexpr):
    """Ascending sort of every row of an (M, N_SORT) tile, all rows handled by a
    single program that loops over the rows.  Each row of N_SORT elements (a
    power of two) is sorted with a classical bitonic sort: for each stage j
    (group size 2^(j+1)) the row is split into groups and, inside each group,
    the two halves are merged after reversing the odd-indexed halves so the pair
    is bitonic.  Every comparison is a vectorised where/sum reduction over the
    whole row tile, so all lanes see identical values and no cross-lane movement
    is required.
    """
    i = tl.arange(0, N_SORT)
    for m in range(M):
        x = tl.load(x_ptr + m * N_SORT + i)

        for j in tl.static_range(0, LOGN):
            gs = 2 * (1 << j)
            hs = 1 << j
            for k in tl.static_range(0, j + 1):
                partner = (i & ~(gs - 1)) | (((i >> k) & 1) * hs) | (i & (hs - 1))
                xp = tl.sum(tl.where(i == partner, x, 0.0))
                lt = x < xp
                swap = lt & (((i >> k) & 1) == 1)
                x = tl.where(i == partner, tl.where(swap, x, xp), x)
                x = tl.where(swap, xp, x)

        tl.store(out_ptr + m * N_SORT + i, x)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        M, K = x.shape
        N = self.out_features

        # power-of-two row width for the in-register bitonic sort
        n_sort = 1
        while n_sort < N:
            n_sort *= 2
        logn = 1
        while (1 << logn) < n_sort:
            logn += 1

        out = torch.empty((M, n_sort), dtype=x.dtype, device=x.device)
        BM = 16
        BN = 16
        BK = 64
        _linear_tanh_sort_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x, self.linear.weight, self.linear.bias, out,
            M, N, K, BM=BM, BN=BN, BK=BK, N_SORT=n_sort)

        # sort each row ascending in a single kernel (one program loops the rows)
        out2 = torch.empty_like(out)
        _sort_bitonic_kernel[(1,)](out, out2, M, N_SORT=n_sort, LOGN=logn)
        return out2
