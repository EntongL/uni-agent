import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(X1, X2, OUT,
                    M, N, K,
                    BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    m_mask = offs_m < M
    n_mask = offs_n < N

    x1_base = X1 + pid_b * M * K
    x2_base = X2 + pid_b * K * N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K):
        a_ptrs = x1_base + offs_m * K + k
        a = tl.load(a_ptrs, mask=m_mask, other=0.0)  # (BM,)
        b_ptrs = x2_base + k * N + offs_n
        b = tl.load(b_ptrs, mask=n_mask, other=0.0)  # (BN,)
        acc += a[:, None] * b[None, :]

    result = tl.exp(acc)

    out_base = OUT + pid_b * M * N
    out_ptrs = out_base + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, M, K = x1.shape
        _, K2, N = x2.shape
        out = torch.empty((B, M, N), device=x1.device, dtype=x1.dtype)

        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_exp_kernel[grid](x1, x2, out, M, N, K, BM=BM, BN=BN)
        return out
