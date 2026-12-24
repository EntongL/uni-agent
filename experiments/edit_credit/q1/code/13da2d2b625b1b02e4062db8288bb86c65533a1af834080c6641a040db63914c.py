import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(X1, X2, Out,
                    M, N, K,
                    stride_x1b, stride_x1m, stride_x1k,
                    stride_x2b, stride_x2k, stride_x2n,
                    stride_ob, stride_om, stride_on,
                    BLOCK_M: tl.constexpr,
                    BLOCK_N: tl.constexpr,
                    BLOCK_K: tl.constexpr):
    b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x1_base = X1 + b * stride_x1b
    x2_base = X2 + b * stride_x2b

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X1.dtype.element_ty)
    for k in tl.range(0, K, BLOCK_K):
        offs_kk = k + offs_k
        mask_k = offs_kk < K
        # a: (BLOCK_M, BLOCK_K)
        a_ptrs = x1_base + offs_m[:, None] * stride_x1m + offs_kk[None, :] * stride_x1k
        a = tl.load(a_ptrs, mask=(mask_m[:, None]) & (mask_k[None, :]), other=0.0)
        # c: (BLOCK_K, BLOCK_N)
        c_ptrs = x2_base + offs_kk[:, None] * stride_x2k + offs_n[None, :] * stride_x2n
        c = tl.load(c_ptrs, mask=(mask_k[:, None]) & (mask_n[None, :]), other=0.0)
        acc += tl.sum(a[:, :, None] * c[None, :, :], axis=1)

    acc = tl.exp(acc)

    out_base = Out + b * stride_ob
    o_ptrs = out_base + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(o_ptrs, acc, mask=(mask_m[:, None]) & (mask_n[None, :]))


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, M, K = x1.shape
        _, _, N = x2.shape
        out = torch.empty((B, M, N), device=x1.device, dtype=x1.dtype)

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16

        grid = (B, triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _bmm_exp_kernel[grid](
            x1, x2, out,
            M, N, K,
            x1.stride(0), x1.stride(1), x1.stride(2),
            x2.stride(0), x2.stride(1), x2.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
