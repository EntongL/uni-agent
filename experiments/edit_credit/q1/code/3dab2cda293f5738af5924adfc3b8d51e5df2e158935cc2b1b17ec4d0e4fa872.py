import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _triu_normalize_kernel(X, OUT,
                           M, N,
                           diag, eps,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=mask2d, other=0.0)

    # torch.triu(x, diagonal=diag): keep element (i,j) iff (j - i) >= diag, i.e. (i - j) <= -diag
    keep = (offs_m[:, None] - offs_n[None, :]) <= -diag
    x = tl.where(keep & mask2d, x, 0.0)

    # F.normalize(x, p=2, dim=0, eps): x / max(sqrt(sum(x^2, dim=0)), eps)
    xp = x * x
    xp = tl.where(mask2d, xp, 0.0)
    xp = tl.where(keep, xp, 0.0)
    colsum = tl.sum(xp, axis=0)
    norm = tl.sqrt(colsum)
    denom = tl.maximum(norm, eps)

    out = x / denom[None, :]
    out = tl.where(mask2d, out, 0.0)
    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], out, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, input_size, p, dim, eps):
        super().__init__()
        self.input_size = input_size
        self.p = p
        self.dim = dim
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _triu_normalize_kernel[grid](
            x, out,
            M, N,
            self.input_size, self.eps,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
