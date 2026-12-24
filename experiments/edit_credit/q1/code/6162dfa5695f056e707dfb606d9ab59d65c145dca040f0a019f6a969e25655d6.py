import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_batch_kernel(X, Y, PART,
                      M, N, K,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """Program b writes PART[b] = sum_{i,j,k} X[b,i,k] * Y[b,k,j]."""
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
        xt = tl.load(x_base + offs_m[:, None] * K + (offs_k + _k)[None, :],
                     mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        yt = tl.load(y_base + (offs_k + _k)[:, None] * N + offs_n[None, :],
                     mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.sum(xt[:, :, None] * yt[None, :, :], axis=1)

    tl.store(PART + b, tl.sum(acc))


@triton.jit
def _bmm_sum_scalar(PART, OUT):
    """Program b atomically adds PART[b] into the scalar OUT[0]."""
    b = tl.program_id(0)
    v = tl.load(PART + b)
    tl.atomic_add(OUT, v)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, _, N = y.shape
        dev = x.device

        part = torch.empty((B,), dtype=x.dtype, device=dev)
        _bmm_batch_kernel[(B,)](x, y, part, M, N, K,
                                BLOCK_M=triton.next_power_of_2(M),
                                BLOCK_N=triton.next_power_of_2(N),
                                BLOCK_K=triton.next_power_of_2(K))

        # scalar OUT[0] = sum over all batches, entirely in Triton
        out = torch.zeros((1,), dtype=x.dtype, device=dev)
        _bmm_sum_scalar[(B,)](part, out)
        return out[0]
