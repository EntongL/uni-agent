import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(X1, X2, OUT,
                    M, N, K,
                    stride_x1_b, stride_x1_m, stride_x1_k,
                    stride_x2_b, stride_x2_k, stride_x2_n,
                    stride_o_b, stride_o_m, stride_o_n,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K

    # Pointers into x1[b, :, :] shape [M, K]
    x1_base = X1 + b * stride_x1_b
    x1_ptrs = x1_base + offs_m[:, None] * stride_x1_m + offs_k[None, :] * stride_x1_k
    # x2[b, :, :] shape [K, N]
    x2_base = X2 + b * stride_x2_b
    x2_ptrs = x2_base + offs_k[:, None] * stride_x2_k + offs_n[None, :] * stride_x2_n

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(x1_ptrs, mask=(mask_m[:, None] & mask_k[None, :]), other=0.0)
        bb = tl.load(x2_ptrs, mask=(mask_k[:, None] & mask_n[None, :]), other=0.0)
        acc += tl.dot(a, bb)
        x1_ptrs += BK * stride_x1_k
        x2_ptrs += BK * stride_x2_k

    acc = tl.exp(acc)

    out_base = OUT + b * stride_o_b
    out_ptrs = out_base + offs_m[:, None] * stride_o_m + offs_n[None, :] * stride_o_n
    tl.store(out_ptrs, acc, mask=(mask_m[:, None] & mask_n[None, :]))


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, M, K = x1.shape
        _, K2, N = x2.shape

        out = torch.empty((B, M, N), device=x1.device, dtype=x1.dtype)

        BM = min(32, M)
        BN = min(32, N)
        BK = min(32, K)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_exp_kernel[grid](
            x1, x2, out,
            M, N, K,
            x1.stride(0), x1.stride(1), x1.stride(2),
            x2.stride(0), x2.stride(1), x2.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            BM=BM, BN=BN, BK=BK,
        )
        return out
