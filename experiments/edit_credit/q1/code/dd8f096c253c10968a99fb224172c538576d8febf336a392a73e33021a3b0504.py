import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_rmsnorm_kernel(X, W, OUT,
                        M, N, eps,
                        BLOCK_N: tl.constexpr):
    row_idx = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    row_ptr = X + row_idx * N
    out_row_ptr = OUT + row_idx * N

    x = tl.load(row_ptr + offs_n, mask=mask_n, other=0.0)
    x_sin = tl.sin(x)

    # RMSNorm: compute mean of squares over the row
    x_sin_sq = tl.where(mask_n, x_sin * x_sin, 0.0)
    ss = tl.sum(x_sin_sq, axis=0)
    mean_sq = ss / N
    rms = tl.rsqrt(mean_sq + eps)

    w = tl.load(W + offs_n, mask=mask_n, other=0.0)
    out = x_sin * rms * w

    tl.store(out_row_ptr + offs_n, out, mask=mask_n)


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
        grid = (M,)
        _sin_rmsnorm_kernel[grid](
            x, self.weight, out,
            M, N, self.eps,
            BLOCK_N=BLOCK_N,
        )
        return out
