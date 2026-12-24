import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(x_ptr, out_ptr, M, N, K,
                              BLOCK_M: tl.constexpr,
                              BLOCK_N: tl.constexpr,
                              BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m_start = pid_m * BLOCK_M
    n_start = pid_n * BLOCK_N

    offs_m = m_start + tl.arange(0, BLOCK_M)
    offs_n = n_start + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    # sum over K -> shape (M, N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        ptr = x_ptr + (offs_m[:, None] * N * K) \
            + (offs_n[None, :] * K) \
            + offs_k[None, None]
        v = tl.load(ptr, mask=(m_mask[:, None] & n_mask[None, :] & k_mask[None, None]),
                    other=0.0)
        acc += tl.sum(v, axis=1)
    # softmax over last dim (N)
    row_max = tl.max(acc, axis=1)
    exp = tl.exp(acc - row_max[:, None])
    denom = tl.sum(exp, axis=1)
    result = exp / denom[:, None]
    # tril: keep where col <= row
    tril_mask = offs_n[None, :] <= offs_m[:, None]
    result = tl.where(tril_mask, result, 0.0)
    tl.store(out_ptr + (offs_m[:, None] * N) + offs_n[None, :],
             result, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        M, N, K = x.shape[0], x.shape[1], x.shape[2]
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
