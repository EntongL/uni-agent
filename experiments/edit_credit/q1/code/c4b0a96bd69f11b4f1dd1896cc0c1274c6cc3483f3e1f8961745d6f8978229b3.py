import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(x_ptr, out_ptr, M, N, K,
                              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                              BLOCK_K: tl.constexpr):
    pid_n = tl.program_id(0)

    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N
    mn_mask = m_mask[:, None] & n_mask[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        for k_i in tl.static_range(BLOCK_K):
            k_idx = k0 + k_i
            x = tl.load(x_ptr + (offs_m[:, None] * N + offs_n[None, :]) * K + k_idx,
                        mask=mn_mask & (k_idx < K),
                        other=0.0)
            acc += x

    row_max = tl.max(acc, axis=1)
    exp = tl.exp(acc - row_max[:, None])
    denom = tl.sum(exp, axis=1)
    result = exp / denom[:, None]

    tril_mask = offs_m[:, None] >= offs_n[None, :]
    result = tl.where(tril_mask, result, 0.0)

    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :],
             result, mask=mn_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        M, N, K = shape[0], shape[1], shape[2]
        out = torch.empty((M, N), device=x.device, dtype=torch.float32)
        BM, BN, BK = 16, 16, 32
        grid = (triton.cdiv(N, BN),)
        _sum_softmax_tril_kernel[grid](
            x, out, M, N, K,
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
        return out
