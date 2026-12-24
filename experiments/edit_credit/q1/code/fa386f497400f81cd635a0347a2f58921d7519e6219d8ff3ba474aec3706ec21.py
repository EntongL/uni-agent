import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_rmsnorm_kernel(X, W, Out,
                        eps,
                        MN, N,
                        BLOCK_MN: tl.constexpr,
                        BLOCK_N: tl.constexpr):
    pid_mn = tl.program_id(0)
    offs_mn = pid_mn * BLOCK_MN + tl.arange(0, BLOCK_MN)
    offs_n = tl.arange(0, BLOCK_N)

    x_ptrs = X + offs_mn[:, None] * N + offs_n[None, :]
    mask_2d = (offs_mn[:, None] < MN) & (offs_n[None, :] < N)

    x = tl.load(x_ptrs, mask=mask_2d, other=0.0)
    x_sin = tl.sin(x)

    # RMSNorm: rms = sqrt(mean(x^2) + eps), out = x / rms * w
    ss = tl.sum(x_sin * x_sin, axis=1) / N
    rrms = 1.0 / tl.sqrt(ss + eps)

    w = tl.load(W + offs_n, mask=offs_n < N, other=0.0)

    out = x_sin * rrms[:, None] * w[None, :]

    out_ptrs = Out + offs_mn[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out, mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, eps):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(embedding_dim))

    def forward(self, x):
        MN, N = x.shape
        out = torch.empty_like(x)
        BLOCK_MN = 16
        BLOCK_N = triton.next_power_of_2(N)
        grid = (triton.cdiv(MN, BLOCK_MN),)
        _sin_rmsnorm_kernel[grid](
            x, self.weight, out,
            self.eps,
            MN, N,
            BLOCK_MN=BLOCK_MN,
            BLOCK_N=BLOCK_N,
        )
        return out
