import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_mm_kernel(
    x1_ptr, x2_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    x1_ptrs = x1_ptr + (offs_m[:, None] * K) + offs_k[None, :]
    x2_ptrs = x2_ptr + (offs_k[:, None] * N) + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        a = tl.load(x1_ptrs, mask=m_mask[:, None], other=0.0)
        a = tl.minimum(tl.maximum(a, 0.0), 6.0)
        b = tl.load(x2_ptrs, mask=n_mask[None, :], other=0.0)
        acc += tl.dot(a, b)
        x1_ptrs += BK
        x2_ptrs += BK * N

    out_ptrs = out_ptr + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M, K = x1.shape
        N = x2.shape[1]
        out = torch.empty((M, N), device=x1.device, dtype=torch.float32)
        BM = 16
        BN = 32
        BK = 32
        grid = (tl.cdiv(M, BM) * tl.cdiv(N, BN),)
        _relu6_mm_kernel[grid](
            x1, x2, out, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
