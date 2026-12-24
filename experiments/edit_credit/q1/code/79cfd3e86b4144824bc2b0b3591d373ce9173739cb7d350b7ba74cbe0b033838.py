import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_persistent(X, Y, OUT, B, M, N, K,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """Single program (grid=(1,)) computes OUT[0] = sum_{b,i,j,k} X[b,i,k]*Y[b,k,j].

    Loops over all batches; per batch a full GEMM over K with an N-tile inner
    reduction. Uses only tl.load / tl.store; no atomics, no extra launches.
    """
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N

    total = tl.zeros((), dtype=X.dtype.element_ty)
    for b in tl.range(0, B):
        x_base = X + b * M * K
        y_base = Y + b * K * N
        batch_acc = tl.zeros((), dtype=X.dtype.element_ty)
        for _k in tl.range(0, K, BLOCK_K):
            k_mask = (offs_k + _k) < K
            xt = tl.load(x_base + offs_m[:, None] * K + (offs_k + _k)[None, :],
                         mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            yt = tl.load(y_base + (offs_k + _k)[:, None] * N + offs_n[None, :],
                         mask=k_mask[:, None] & n_mask[None, :], other=0.0)
            # sum over k-tile: (BLOCK_M, BLOCK_N) -> reduce k axis
            batch_acc += tl.sum(tl.sum(xt[:, :, None] * yt[None, :, :], axis=1))
        total += batch_acc

    tl.store(OUT, total)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, _, N = y.shape
        dev = x.device

        out = torch.empty((1,), dtype=x.dtype, device=dev)
        _bmm_sum_persistent[(1,)](x, y, out, B, M, N, K,
                                  BLOCK_M=triton.next_power_of_2(M),
                                  BLOCK_N=triton.next_power_of_2(N),
                                  BLOCK_K=triton.next_power_of_2(K))
        return out[0]
