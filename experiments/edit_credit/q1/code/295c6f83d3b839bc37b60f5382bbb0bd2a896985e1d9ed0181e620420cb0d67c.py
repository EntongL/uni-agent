import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_scalar_kernel(X1, X2, OUT,
                           M, N, K,
                           BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_mn = mask_m[:, None] & mask_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K):
        x1v = tl.load(X1 + pid_b * M * K + offs_m * K + k, mask=mask_m, other=0.0).to(tl.float32)
        x2v = tl.load(X2 + pid_b * K * N + k * N + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        acc += x1v[:, None] * x2v[None, :]

    res = tl.exp(acc)
    out_ptrs = OUT + pid_b * M * N + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res, mask=mask_mn)


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, M, K = x1.shape
        _, K2, N = x2.shape
        out = torch.empty((B, M, N), device=x1.device, dtype=torch.float32)

        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_exp_scalar_kernel[grid](x1, x2, out, M, N, K, BM=BM, BN=BN)
        return out
