import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(x1_ptr, x2_ptr, out_ptr,
                    M, K, N,
                    sxb, sxm, sxk,
                    syb, syk, syn,
                    sob, som, son,
                    BLOCK_M: tl.constexpr,
                    BLOCK_K: tl.constexpr,
                    BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x1_base = x1_ptr + pid_b * sxb
    x2_base = x2_ptr + pid_b * syb

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, K, BLOCK_K):
        a_ptrs = x1_base + offs_m[:, None] * sxm + (offs_k + _k)[None, :] * sxk
        b_ptrs = x2_base + (offs_k + _k)[:, None] * syk + offs_n[None, :] * syn
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_n[None, :] < N), other=0.0)
        acc += tl.dot(a, b)

    res = tl.exp(acc)

    out_base = out_ptr + pid_b * sob
    out_ptrs = out_base + offs_m[:, None] * som + offs_n[None, :] * son
    tl.store(out_ptrs, res, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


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

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N), B)
        _bmm_exp_kernel[grid](
            x1, x2, out,
            M, K, N,
            M * K, M, 1,
            K * N, K, 1,
            M * N, M, 1,
            BLOCK_M=BLOCK_M,
            BLOCK_K=BLOCK_K,
            BLOCK_N=BLOCK_N,
        )
        return out
