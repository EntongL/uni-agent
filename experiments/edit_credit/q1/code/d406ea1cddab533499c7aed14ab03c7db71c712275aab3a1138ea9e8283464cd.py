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
    w_ptrs = W + offs_n

    mask_mn = offs_mn < MN
    x_mask = mask_mn[:, None] & (offs_n[None, :] < N)

    x = tl.load(x_ptrs, mask=x_mask, other=0.0)
    w = tl.load(w_ptrs, mask=offs_n < N, other=0.0)

    # sin(x)
    sx = tl.sin(x)

    # RMSNorm: sx * rsqrt(mean(sx^2, axis=-1) + eps) * w
    ss = tl.sum(sx * sx, axis=1) / N
    rms = tl.rsqrt(ss + eps)

    out = sx * rms[:, None] * w[None, :]

    out_ptrs = Out + offs_mn[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out, mask=x_mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, eps):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(embedding_dim))

    def forward(self, x):
        MN, N = x.shape
        x_2d = x.reshape(-1, N)
        MN = x_2d.shape[0]
        out = torch.empty_like(x_2d)

        BLOCK_MN = 16
        BLOCK_N = triton.next_power_of_2(N)

        grid = (triton.cdiv(MN, BLOCK_MN),)
        _sin_rmsnorm_kernel[grid](
            x_2d, self.weight, out,
            self.eps,
            MN, N,
            BLOCK_MN=BLOCK_MN,
            BLOCK_N=BLOCK_N,
        )
        return out.reshape(x.shape)
