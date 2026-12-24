import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(x_ptr, out_ptr, M, N, K,
                              dim: tl.constexpr,
                              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                              BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    if dim == 2:
        # sum over K -> (M, N); softmax over N; tril over (M, N)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = offs_m < M
        n_mask = offs_n < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            k_mask = offs_k < K
            x = tl.load(x_ptr + (offs_m[:, None] * N + offs_n[None, :]) * K
                        + offs_k[None, None],
                        mask=m_mask[:, None] & n_mask[None, :] & k_mask[None, None],
                        other=0.0)
            acc += tl.sum(x, axis=2)

        # softmax over N (last dim)
        row_max = tl.max(acc, axis=1)
        exp = tl.exp(acc - row_max[:, None])
        denom = tl.sum(exp, axis=1)
        result = exp / denom[:, None]

        # tril: keep where row index >= col index (m >= n)
        tril_mask = offs_m[:, None] >= offs_n[None, :]
        result = tl.where(tril_mask, result, 0.0)

        tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :],
                 result, mask=m_mask[:, None] & n_mask[None, :])
    else:
        # dim in {0, 1}: generic fallback handled by separate kernel path
        pass


@triton.jit
def _sum_softmax_tril_kernel_dim1(x_ptr, out_ptr, M, N, K,
                                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                                   BLOCK_K: tl.constexpr):
    # sum over N -> (M, K); softmax over K; tril over (M, K)
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    k_mask = offs_k < K

    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
    for n0 in range(0, N, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N
        x = tl.load(x_ptr + offs_m[:, None] * N * K
                    + offs_n[None, :] * K
                    + offs_k[None, None],
                    mask=m_mask[:, None] & n_mask[None, :] & k_mask[None, None],
                    other=0.0)
        acc += tl.sum(x, axis=1)

    row_max = tl.max(acc, axis=1)
    exp = tl.exp(acc - row_max[:, None])
    denom = tl.sum(exp, axis=1)
    result = exp / denom[:, None]

    tril_mask = offs_m[:, None] >= offs_k[None, :]
    result = tl.where(tril_mask, result, 0.0)

    tl.store(out_ptr + offs_m[:, None] * K + offs_k[None, :],
             result, mask=m_mask[:, None] & k_mask[None, None])


@triton.jit
def _sum_softmax_tril_kernel_dim0(x_ptr, out_ptr, M, N, K,
                                   BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                                   BLOCK_M: tl.constexpr):
    # sum over M -> (N, K); softmax over K; tril over (N, K)
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    n_mask = offs_n < N
    k_mask = offs_k < K

    acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    for m0 in range(0, M, BLOCK_M):
        offs_m = m0 + tl.arange(0, BLOCK_M)
        m_mask = offs_m < M
        x = tl.load(x_ptr + offs_m[:, None] * N * K
                    + offs_n[None, :] * K
                    + offs_k[None, None],
                    mask=m_mask[:, None] & n_mask[None, :] & k_mask[None, None],
                    other=0.0)
        acc += tl.sum(x, axis=0)

    row_max = tl.max(acc, axis=1)
    exp = tl.exp(acc - row_max[:, None])
    denom = tl.sum(exp, axis=1)
    result = exp / denom[:, None]

    tril_mask = offs_n[:, None] >= offs_k[None, :]
    result = tl.where(tril_mask, result, 0.0)

    tl.store(out_ptr + offs_n[:, None] * K + offs_k[None, :],
             result, mask=n_mask[:, None] & k_mask[None, None])


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        if self.num_dims == 2:
            M, N, K = shape[0], shape[1], shape[2]
            out = torch.empty((M, N), device=x.device, dtype=torch.float32)
            BM, BN, BK = 16, 32, 32
            grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
            _sum_softmax_tril_kernel[grid](
                x, out, M, N, K, dim=2,
                BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
        elif self.num_dims == 1:
            M, N, K = shape[0], shape[1], shape[2]
            out = torch.empty((M, K), device=x.device, dtype=torch.float32)
            BM, BN, BK = 16, 32, 32
            grid = (triton.cdiv(M, BM), triton.cdiv(K, BK))
            _sum_softmax_tril_kernel_dim1[grid](
                x, out, M, N, K,
                BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
        else:
            M, N, K = shape[0], shape[1], shape[2]
            out = torch.empty((N, K), device=x.device, dtype=torch.float32)
            BM, BN, BK = 16, 32, 32
            grid = (triton.cdiv(N, BN), triton.cdiv(K, BK))
            _sum_softmax_tril_kernel_dim0[grid](
                x, out, M, N, K,
                BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
        return out
