import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(x1_ptr, x2_ptr, out_ptr,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                    M, N, K):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x1_base = x1_ptr + pid_b * (M * K)
    x2_base = x2_ptr + pid_b * (K * N)

    a_ptrs = x1_base + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = x2_base + offs_k[:, None] * N + offs_n[None, :]

    a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
    b_mask = (offs_k[:, None] < K) & (offs_n[None, :] < N)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK * N

    res = tl.exp(acc)

    out_base = out_ptr + pid_b * (M * N)
    out_ptrs = out_base + offs_m[:, None] * N + offs_n[None, :]
    out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(out_ptrs, res, mask=out_mask)


def _run_bmm_exp(x1, x2):
    B, M, K = x1.shape
    _, _, N = x2.shape
    out = torch.empty((B, M, N), device=x1.device, dtype=x1.dtype)
    BM = max(16, triton.next_power_of_2(M))
    BN = max(16, triton.next_power_of_2(N))
    BK = max(16, triton.next_power_of_2(K))
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
    _bmm_exp_kernel[grid](x1, x2, out, BM=BM, BN=BN, BK=BK, M=M, N=N, K=K)
    return out


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        return _run_bmm_exp(x1, x2)
