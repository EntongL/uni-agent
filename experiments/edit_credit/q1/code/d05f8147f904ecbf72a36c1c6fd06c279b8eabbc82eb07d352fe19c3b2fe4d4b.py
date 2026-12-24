import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(X1, X2, OUT,
                    B, M, N, K,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x1_base = X1 + pid_b * M * K
    x2_base = X2 + pid_b * K * N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a_ptrs = x1_base + (offs_m[:, None]) * K + (offs_k[None, :] + k)
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M), other=0.0)
        b_ptrs = x2_base + (offs_k[:, None] + k) * N + offs_n[None, :]
        b = tl.load(b_ptrs, mask=(offs_n[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)

    result = tl.exp(acc)

    out_base = OUT + pid_b * M * N
    out_ptrs = out_base + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, M, K = x1.shape
        _, K2, N = x2.shape
        out = torch.empty((B, M, N), device=x1.device, dtype=x1.dtype)

        BM = min(triton.next_power_of_2(M), 16)
        BN = min(triton.next_power_of_2(N), 16)
        BK = min(triton.next_power_of_2(K), 16)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_exp_kernel[grid](x1, x2, out, B, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
