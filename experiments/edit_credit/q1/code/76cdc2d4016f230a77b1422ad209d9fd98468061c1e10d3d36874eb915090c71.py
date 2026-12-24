import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_rmsnorm_kernel(X, W, OUT,
                        eps,
                        M, N,
                        BLOCK_M: tl.constexpr,
                        BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask2d = mask_m[:, None] & (offs_n[None, :] < N)

    x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptrs, mask=mask2d, other=0.0)

    # sin(x)
    sx = tl.sin(x)

    # RMSNorm: rms = rsqrt(mean(sx^2, axis=-1) + eps)
    sq_sum = tl.sum(sx * sx, axis=1)  # shape (BLOCK_M,)
    mean_sq = sq_sum / N
    rstd = 1.0 / tl.sqrt(mean_sq + eps)  # shape (BLOCK_M,)

    # Load weight
    w_ptrs = W + offs_n
    w = tl.load(w_ptrs, mask=(offs_n < N), other=0.0)  # shape (BLOCK_N,)

    # output = sx * rstd[:, None] * w[None, :]
    out = sx * rstd[:, None] * w[None, :]

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out, mask=mask2d)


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
        BLOCK_M = min(triton.next_power_of_2(M), 64)
        grid = (triton.cdiv(M, BLOCK_M),)
        _sin_rmsnorm_kernel[grid](
            x, self.weight, out,
            self.eps,
            M, N,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )
        return out
