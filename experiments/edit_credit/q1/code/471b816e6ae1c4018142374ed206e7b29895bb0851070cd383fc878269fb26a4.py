import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_rmsnorm_kernel(X, W, OUT,
                        eps,
                        n_rows, N,
                        BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    x_base = X + row * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_base + offs, mask=mask)
    s = tl.sin(x)
    # RMS over full row
    ss = tl.sum(tl.where(mask, s * s, 0.0)) / N
    rstd = tl.rsqrt(ss + eps)
    w = tl.load(W + offs, mask=mask)
    y = s * rstd * w
    tl.store(OUT + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, eps):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(embedding_dim))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_rows = x.numel() // self.embedding_dim
        N = self.embedding_dim
        BLOCK_N = triton.next_power_of_2(N)
        _sin_rmsnorm_kernel[(n_rows,)](
            x, self.weight, out, self.eps, n_rows, N, BLOCK_N=BLOCK_N
        )
        return out
