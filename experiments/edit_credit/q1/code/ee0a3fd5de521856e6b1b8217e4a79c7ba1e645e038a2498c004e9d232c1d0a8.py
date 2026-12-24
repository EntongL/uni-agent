import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_bmm_kernel(X, Y, Out,
                     clip_value,
                     B, M, K, N,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    # x base for batch b: X + b*M*K
    x_base = X + pid_b.to(tl.int64) * (M * K)
    y_base = Y + pid_b.to(tl.int64) * (K * N)
    out_base = Out + pid_b.to(tl.int64) * (M * N)

    x_ptrs = x_base + offs_m[:, None] * K + offs_k[None, :]
    y_ptrs = y_base + offs_k[:, None] * N + offs_n[None, :]

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K

    mask_x = mask_m[:, None] & mask_k[None, :]
    mask_y = mask_k[:, None] & mask_n[None, :]

    acc = tl.zeros((BM, BN), dtype=Out.dtype.element_ty)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(x_ptrs, mask=mask_x, other=0.0)
        a = tl.clamp(a, -clip_value, clip_value)
        bmat = tl.load(y_ptrs, mask=mask_y, other=0.0)
        acc = tl.dot(a, bmat, acc)
        x_ptrs += BK
        y_ptrs += BK * N

    out_ptrs = out_base + offs_m[:, None] * N + offs_n[None, :]
    mask_out = mask_m[:, None] & mask_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_out)


class ModelNew(nn.Module):
    def __init__(self, clip_value, shared_dim):
        super().__init__()
        self.clip_value = clip_value
        self.shared_dim = shared_dim

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        out = torch.empty((B, M, N), device=x.device, dtype=x.dtype)

        BM = min(triton.next_power_of_2(M), 32)
        BN = min(triton.next_power_of_2(N), 32)
        BK = min(triton.next_power_of_2(K), 32)
        BM = max(BM, 16)
        BN = max(BN, 16)
        BK = max(BK, 16)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _clip_bmm_kernel[grid](x, y, out,
                               self.clip_value,
                               B, M, K, N,
                               BM=BM, BN=BN, BK=BK)
        return out
