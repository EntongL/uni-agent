import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_rmsnorm_kernel(X, W, OUT,
                        eps,
                        MN, N,
                        BLOCK_MN: tl.constexpr,
                        BLOCK_N: tl.constexpr):
    pid_mn = tl.program_id(0)
    offs_mn = pid_mn * BLOCK_MN + tl.arange(0, BLOCK_MN)
    offs_n = tl.arange(0, BLOCK_N)

    x_ptrs = X + offs_mn[:, None] * N + offs_n[None, :]
    x_mask = (offs_mn[:, None] < MN)
    x = tl.load(x_ptrs, mask=x_mask, other=0.0)

    # sin
    x_sin = tl.sin(x)

    # RMSNorm: rms = sqrt(mean(x^2) + eps), out = x / rms * w
    x_sq_mean = tl.sum(x_sin * x_sin, axis=1) / N
    rms = tl.rsqrt(x_sq_mean + eps)

    w_ptrs = W + offs_n
    w = tl.load(w_ptrs)

    out = x_sin * rms[:, None] * w[None, :]

    out_ptrs = OUT + offs_mn[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out, mask=x_mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, eps):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(embedding_dim))

    def forward(self, x):
        MN, N = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        BLOCK_MN = 16
        BLOCK_N = N
        grid = (triton.cdiv(MN, BLOCK_MN),)
        _sin_rmsnorm_kernel[grid](
            x, self.weight, out,
            self.eps,
            MN, N,
            BLOCK_MN=BLOCK_MN,
            BLOCK_N=BLOCK_N,
        )
        return out
