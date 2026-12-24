import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(x1_ptr, x2_ptr, out_ptr,
                    M, N, K,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x1_base = x1_ptr + pid_b * M * K
    x2_base = x2_ptr + pid_b * K * N

    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_offs = k0 + offs_k
        k_mask = k_offs < K
        a = tl.load(x1_base + offs_m[:, None] * K + k_offs[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(x2_base + k_offs[:, None] * N + offs_n[None, :],
                    mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.sum(a[:, :, None] * b[None, :, :], 1)

    acc = tl.exp(acc)

    out_base = out_ptr + pid_b * M * N
    tl.store(out_base + offs_m[:, None] * N + offs_n[None, :],
             acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, M, K = x1.shape
        N = x2.shape[2]
        out = torch.empty((B, M, N), dtype=x1.dtype, device=x1.device)
        grid = (triton.cdiv(M, 8), triton.cdiv(N, 8), B)
        _bmm_exp_kernel[grid](x1, x2, out, M, N, K, BM=8, BN=8, BK=8)
        return out
