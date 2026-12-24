import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_rmsnorm_kernel(X, W, OUT,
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

    x_ptr = X + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptr, mask=mask2d, other=0.0)

    x_sin = tl.sin(x)

    # RMSNorm over full N dimension (BLOCK_N >= N, padded with zeros)
    x_sin_sq = x_sin * x_sin
    x_sin_sq_masked = tl.where(mask_n[None, :], x_sin_sq, 0.0)
    ss = tl.sum(x_sin_sq_masked, axis=1)  # shape (BLOCK_M,)
    mean_sq = ss / N
    rms = tl.rsqrt(mean_sq + eps)  # shape (BLOCK_M,)

    # Load weight (shape N, but we load BLOCK_N with mask)
    w_ptr = W + offs_n
    w = tl.load(w_ptr, mask=mask_n, other=0.0)  # shape (BLOCK_N,)

    out = x_sin * rms[:, None] * w[None, :]

    out_ptr = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptr, out, mask=mask2d)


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
            M, N,
            self.eps,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )
        return out
