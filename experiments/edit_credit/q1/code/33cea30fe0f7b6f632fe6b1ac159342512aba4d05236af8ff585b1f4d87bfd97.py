import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_rmsnorm_kernel(X_ptr, W_ptr, OUT_ptr,
                        M, N,
                        eps,
                        BLOCK_M: tl.constexpr,
                        BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    x = tl.load(X_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d, other=0.0)

    # sin(x)
    sx = tl.sin(x)

    # RMSNorm: x * rsqrt(mean(x^2, dim=-1) + eps) * weight
    ss = tl.sum(sx * sx, axis=1) / N
    rrms = tl.rsqrt(ss + eps)

    w = tl.load(W_ptr + offs_n, mask=mask_n, other=0.0)

    out = sx * rrms[:, None] * w[None, :]

    tl.store(OUT_ptr + offs_m[:, None] * N + offs_n[None, :], out, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, eps):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(embedding_dim))

    def forward(self, x):
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_M = max(1, min(64, triton.next_power_of_2(M)))
        grid = (triton.cdiv(M, BLOCK_M),)
        _sin_rmsnorm_kernel[grid](
            x, self.weight, out,
            M, N,
            self.eps,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )
        return out
