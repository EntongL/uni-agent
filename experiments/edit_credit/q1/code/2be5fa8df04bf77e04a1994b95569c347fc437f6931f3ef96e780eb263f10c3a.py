import math

import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_abs_kernel(
    x1_ptr, x2_ptr, out_ptr,
    B, K, N,
    stride_x1_b, stride_x1_k, stride_x1_n,
    stride_x2_b, stride_x2_m, stride_x2_n,
    stride_out_b, stride_out_m, stride_out_n,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # Each program handles one (batch, m-tile, n-tile)
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    num_m = tl.cdiv(K, BLOCK_M)
    tiles_per_batch = num_m * num_n
    b = pid // tiles_per_batch
    rem = pid % tiles_per_batch
    m_tile = rem // num_n
    n_tile = rem % num_n

    offs_m = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < K
    n_mask = offs_n < N

    x1_ptrs = x1_ptr + b * stride_x1_b + offs_m[:, None] * stride_x1_k + offs_k[None, :] * stride_x1_n
    x2_ptrs = x2_ptr + b * stride_x2_b + offs_k[:, None] * stride_x2_m + offs_n[None, :] * stride_x2_n

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        a = tl.load(x1_ptrs, mask=m_mask[:, None] & (offs_k[None, :] + k0 < K), other=0.0)
        bmat = tl.load(x2_ptrs, mask=(offs_k[:, None] + k0 < K) & n_mask[None, :], other=0.0)
        acc += tl.dot(a, bmat)
        x1_ptrs += BLOCK_K * stride_x1_n
        x2_ptrs += BLOCK_K * stride_x2_m

    acc = tl.abs(acc)
    out_ptrs = out_ptr + b * stride_out_b + offs_m[:, None] * stride_out_m + offs_n[None, :] * stride_out_n
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, batch_size, num_matrices, matrix_size):
        super(ModelNew, self).__init__()
        self.batch_size = batch_size
        self.num_matrices = num_matrices
        self.matrix_size = matrix_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, K, N = x1.shape
        out = torch.empty((B, K, N), device=x1.device, dtype=x1.dtype)

        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 32

        num_m = math.ceil(K / BLOCK_M)
        num_n = math.ceil(N / BLOCK_N)
        grid = (B * num_m * num_n,)

        _bmm_abs_kernel[grid](
            x1, x2, out,
            B, K, N,
            x1.stride(0), x1.stride(1), x1.stride(2),
            x2.stride(0), x2.stride(1), x2.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        return out
