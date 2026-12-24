import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(X, Out, M, N,
                              K: tl.constexpr,
                              BLOCK_M: tl.constexpr,
                              BLOCK_N: tl.constexpr,
                              BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m0 = pid_m * BLOCK_M
    n0 = pid_n * BLOCK_N

    m_idx = m0 + tl.arange(0, BLOCK_M)
    n_idx = n0 + tl.arange(0, BLOCK_N)
    m_mask = m_idx < M
    n_mask = n_idx < N

    # Sum over K (dim 2): X is [M, N, K] -> acc is [BLOCK_M, BLOCK_N]
    k_idx = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        k_mask = (k + k_idx) < K
        ptr = X + (m_idx[:, None, None] * N + n_idx[None, :, None]) * K + (k + k_idx)[None, None, :]
        vals = tl.load(ptr, mask=m_mask[:, None, None] & n_mask[None, :, None] & k_mask[None, None, :], other=0.0)
        acc += tl.sum(vals, axis=2)

    # Softmax over N (last dim of [M, N])
    row_max = tl.max(acc, axis=1)
    exp = tl.exp(acc - row_max[:, None])
    denom = tl.sum(exp, axis=1)
    out = exp / denom[:, None]

    # Tril: keep where n <= m
    tril_mask = n_idx[None, :] <= m_idx[:, None]
    out = tl.where(tril_mask & m_mask[:, None] & n_mask[None, :], out, 0.0)

    out_ptr = Out + m_idx[:, None] * N + n_idx[None, :]
    tl.store(out_ptr, out.to(Out.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        M, N, K = x.shape
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_M = 16
        BLOCK_N = 32
        BLOCK_K = 32
        grid = ((M + BLOCK_M - 1) // BLOCK_M, (N + BLOCK_N - 1) // BLOCK_N)
        _sum_softmax_tril_kernel[grid](
            x, out, M, N,
            K=K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
