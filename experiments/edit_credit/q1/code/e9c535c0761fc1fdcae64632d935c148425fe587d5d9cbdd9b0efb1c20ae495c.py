import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_matmul_kernel(
    x_ptr, other_ptr, weight_ptr, out_ptr,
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

    # x is (M, K); for each row m, mask[m] = any_k (x[m,k] == other[k])
    # Since K is small and fixed per block, load the whole row of x and other.
    offs_k = tl.arange(0, BLOCK_K)
    k_mask = offs_k < K
    x = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                mask=m_mask[:, None] & k_mask[None, :], other=0.0)
    other = tl.load(other_ptr + offs_k, mask=k_mask, other=0.0)
    mask = (x == other[None, :]).any(axis=1).to(tl.float32)  # (BLOCK_M,)

    # out[m, n] = sum_k mask[m] * weight[k, n] = mask[m] * sum_k weight[k, n]
    w = tl.load(weight_ptr + offs_k[:, None] * N + offs_n[None, :],
                mask=k_mask[:, None] & n_mask[None, :], other=0.0)  # (BLOCK_K, BLOCK_N)
    col_sum = tl.sum(w, axis=0)  # (BLOCK_N,)
    acc = mask[:, None] * col_sum[None, :]

    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, other_size, matmul_size):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_size))
        self.matmul_weight = nn.Parameter(torch.randn(matmul_size))

    def forward(self, x):
        x = x.contiguous()
        other = self.other.contiguous()
        weight = self.matmul_weight.contiguous()
        M = x.shape[0]
        K = x.shape[1]
        N = weight.shape[1]
        out = torch.empty((M, N), dtype=torch.float32, device=x.device)

        BLOCK_M = 32
        BLOCK_N = 64
        BLOCK_K = 32
        grid = ((M + BLOCK_M - 1) // BLOCK_M, (N + BLOCK_N - 1) // BLOCK_N)
        _isin_matmul_kernel[grid](
            x, other, weight, out, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
