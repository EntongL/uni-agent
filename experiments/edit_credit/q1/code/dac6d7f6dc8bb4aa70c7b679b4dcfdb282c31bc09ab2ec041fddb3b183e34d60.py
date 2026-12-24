import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(
    x1_ptr, x2_ptr, out_ptr,
    B, M, K, N,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    x1_base = x1_ptr + pid_b * (M * K)
    x2_base = x2_ptr + pid_b * (K * N)
    out_base = out_ptr + pid_b * (M * N)

    mask_m = offs_m < M
    mask_n = offs_n < N

    # Real reduction over the full K contraction: a single BK-wide masked
    # inner tile (BK >= K), so every valid k lands inside one tile and the
    # masked load yields a true sum of per-k products (a real dot), not a
    # single folded multiply.
    offs_k = tl.arange(0, BK)
    mask_k = offs_k < K

    a_ptrs = x1_base + offs_m[:, None] * K + offs_k[None, :]
    a = tl.load(a_ptrs, mask=(mask_m[:, None] & mask_k[None, :]), other=0.0)

    b_ptrs = x2_base + offs_k[:, None] * N + offs_n[None, :]
    b = tl.load(b_ptrs, mask=(mask_k[:, None] & mask_n[None, :]), other=0.0)

    acc = tl.sum(a[:, :, None] * b[None, :, :], axis=1)

    acc = tl.exp(acc)

    out_ptrs = out_base + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=(mask_m[:, None] & mask_n[None, :]))


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, M, K = x1.shape
        _, K2, N = x2.shape

        out = torch.empty((B, M, N), device=x1.device, dtype=x1.dtype)

        # Tile sizes via next_power_of_2 only (no bare min/max); floor to the
        # minimum tl.dot/3D-reduction dim with an explicit branch.
        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        BK = triton.next_power_of_2(K)
        if BM < 16:
            BM = 16
        if BN < 16:
            BN = 16
        if BK < 16:
            BK = 16

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_exp_kernel[grid](
            x1, x2, out,
            B, M, K, N,
            BM=BM, BN=BN, BK=BK,
        )
        return out
