import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(X, Y, PART,
                    M, N, K,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """One program handles one batch b and writes PART[b] = sum_{i,j,k} X[b,i,k]*Y[b,k,j]."""
    b = tl.program_id(0)
    x_base = X + b * M * K
    y_base = Y + b * K * N

    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)
    for _k in tl.range(0, K, BLOCK_K):
        k_mask = (offs_k + _k) < K
        # xt[i, kk] = X[b, i, k]  shape (BLOCK_M, BLOCK_K)
        xt = tl.load(x_base + offs_m[:, None] * K + (offs_k + _k)[None, :],
                     mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # yt[jj, kk] = Y[b, k, j]  shape (BLOCK_N, BLOCK_K)
        yt = tl.load(y_base + (offs_k + _k)[:, None] * N + offs_n[None, :],
                     mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        # acc[i, j] += sum_kk xt[i, kk] * yt[j, kk]
        acc += tl.sum(xt[:, :, None] * yt[None, :, :], axis=1)

    tl.store(PART + b, tl.sum(acc))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, _, N = y.shape

        part = torch.empty((B,), dtype=x.dtype, device=x.device)
        _bmm_sum_kernel[(B,)](x, y, part, M, N, K,
                              BLOCK_M=triton.next_power_of_2(M),
                              BLOCK_N=triton.next_power_of_2(N),
                              BLOCK_K=triton.next_power_of_2(K))
        return part.sum()
