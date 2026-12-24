import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(x1_ptr, x2_ptr, out_ptr,
                    M, N,
                    BLOCK_M: tl.constexpr,
                    BLOCK_N: tl.constexpr,
                    K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, K)

    m_mask = offs_m[:, None] < M
    n_mask = offs_n[None, :] < N
    k_mask = offs_k[None, :] < K

    x1_base = x1_ptr + pid_b * M * K
    x2_base = x2_ptr + pid_b * K * N

    a_ptrs = x1_base + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = x2_base + offs_k[:, None] * N + offs_n[None, :]

    a = tl.load(a_ptrs, mask=m_mask & k_mask, other=0.0)
    b = tl.load(b_ptrs, mask=k_mask & n_mask, other=0.0)

    acc = tl.sum(a[:, :, None] * b[None, :, :], axis=1)

    res = tl.exp(acc)

    out_base = out_ptr + pid_b * M * N
    out_ptrs = out_base + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res, mask=m_mask & n_mask)


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, M, K = x1.shape
        _, K2, N = x2.shape
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        out = torch.empty((B, M, N), dtype=x1.dtype, device=x1.device)

        BLOCK_M = 8
        BLOCK_N = 8

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N), B)
        _bmm_exp_kernel[grid](
            x1, x2, out,
            M, N,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            K=K,
        )
        return out
