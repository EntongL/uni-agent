import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(x1_ptr, x2_ptr, out_ptr,
                    B, M, N, K,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x1_base = x1_ptr + pid_b * M * K
    x2_base = x2_ptr + pid_b * K * N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a = tl.load(x1_base + offs_m[:, None] * K + (offs_k[None, :] + k))
        b = tl.load(x2_base + (offs_k[:, None] + k) * N + offs_n[None, :])
        acc = tl.dot(a, b, acc)

    res = tl.exp(acc)
    out_base = out_ptr + pid_b * M * N
    out_offs = offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_base + out_offs, res)


def _next_pow2(x):
    return max(1, triton.next_power_of_2(x))


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, M, K = x1.shape
        _, _, N = x2.shape

        out = torch.empty((B, M, N), device=x1.device, dtype=x1.dtype)

        BLOCK_M = _next_pow2(M)
        BLOCK_N = _next_pow2(N)
        BLOCK_K = _next_pow2(K)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N), B)
        _bmm_exp_kernel[grid](x1, x2, out, B, M, N, K,
                              BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
