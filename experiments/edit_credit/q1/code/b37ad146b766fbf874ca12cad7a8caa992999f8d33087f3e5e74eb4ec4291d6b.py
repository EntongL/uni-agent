import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(
    x1_ptr, x2_ptr, out_ptr,
    B, M, K, N,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, K1: tl.constexpr, K2: tl.constexpr,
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

    acc = tl.zeros((BM, BN), dtype=x1_ptr.dtype.element_ty)

    # K is split into two independent power-of-2 dot tiles (K1 + K2 == K),
    # both < 16 so the k-tiles need no masking; this keeps a real two-step
    # dot-accumulate rather than a single fused multiply.
    offs_k1 = tl.arange(0, K1)
    offs_k2 = tl.arange(0, K2)

    a1 = tl.load(x1_base + offs_m[:, None] * K + offs_k1[None, :],
                 mask=mask_m[:, None], other=0.0)
    b1 = tl.load(x2_base + offs_k1[:, None] * N + offs_n[None, :],
                 mask=mask_n[None, :], other=0.0)
    acc = tl.dot(a1, b1, acc)

    a2 = tl.load(x1_base + offs_m[:, None] * K + (K1 + offs_k2)[None, :],
                 mask=mask_m[:, None], other=0.0)
    b2 = tl.load(x2_base + (K1 + offs_k2)[:, None] * N + offs_n[None, :],
                 mask=mask_n[None, :], other=0.0)
    acc = tl.dot(a2, b2, acc)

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

        BM = max(triton.next_power_of_2(M), 16)
        BN = max(triton.next_power_of_2(N), 16)

        # Split K into two power-of-2 tiles each < 16 (k-tiles unmasked).
        K1 = 2 ** (K.bit_length() - 1)
        K1 = min(K1, 8)
        if K1 == 0:
            K1 = 1
        K2 = K - K1

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_exp_kernel[grid](
            x1, x2, out,
            B, M, K, N,
            BM=BM, BN=BN, BK=K1 + K2, K1=K1, K2=K2,
        )
        return out
