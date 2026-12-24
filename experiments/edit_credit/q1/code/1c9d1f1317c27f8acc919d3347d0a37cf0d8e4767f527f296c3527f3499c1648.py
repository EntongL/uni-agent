import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(X1, X2, OUT,
                    M, N, K,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Canonical fused batched-GEMM template: one (m,n) tile per program,
    # loop over K in the third program dim, tl.dot accumulate.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    # (B, M, K) and (B, K, N); batch stride via 3rd pid
    a_ptrs = X1 + pid_b * (M * K) + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = X2 + pid_b * (K * N) + offs_k[:, None] * N + offs_n[None, :]
    c_ptrs = OUT + pid_b * (M * N) + offs_m[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        b_ptrs += BK * N

    acc = tl.exp(acc)
    tl.store(c_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, M, K = x1.shape
        _, K2, N = x2.shape
        assert K == K2
        out = torch.empty((B, M, N), device=x1.device, dtype=x1.dtype)

        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        BK = triton.next_power_of_2(K)
        BM = max(BM, 16)
        BN = max(BN, 16)
        BK = max(BK, 16)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_exp_kernel[grid](x1, x2, out, M, N, K,
                              BM=BM, BN=BN, BK=BK,
                              num_warps=4, num_stages=2)
        return out
