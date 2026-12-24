import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(
    x_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    # Sum over dim 2 (K) -> shape (BLOCK_M, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        # 3D load: (BLOCK_M, BLOCK_N, BLOCK_K)
        ptrs = x_ptr + (offs_m[:, None, None] * N + offs_n[None, :, None]) * K + offs_k[None, None, :]
        mask = m_mask[:, None, None] & n_mask[None, :, None] & k_mask[None, None, :]
        v = tl.load(ptrs, mask=mask, other=0.0)
        acc += tl.sum(v, axis=2)

    # Softmax over dim -1 (N, axis=1)
    row_max = tl.max(acc, axis=1)
    exp = tl.exp(acc - row_max[:, None])
    denom = tl.sum(exp, axis=1)
    result = exp / denom[:, None]

    # tril: keep where row index (m) >= col index (n)
    tril_mask = offs_m[:, None] >= offs_n[None, :]
    result = tl.where(tril_mask, result, 0.0)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        M, N, K = shape[0], shape[1], shape[2]
        out = torch.empty((M, N), dtype=torch.float32, device=x.device)
        BLOCK_M = 16
        BLOCK_N = 32
        BLOCK_K = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _sum_softmax_tril_kernel[grid](
            x, out, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
