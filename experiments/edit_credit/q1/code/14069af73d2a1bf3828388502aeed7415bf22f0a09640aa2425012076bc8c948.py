import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_normalize_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    diagonal,
    p,
    dim,
    eps,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)

    # torch.triu(x, diagonal=diagonal): keep element (i, j) iff j - i >= diagonal
    keep = (offs_n[None, :] - offs_m[:, None]) >= diagonal
    x = tl.where(keep & mask, x, 0.0)

    # F.normalize(x, p=p, dim=dim, eps=eps)
    if dim == 0:
        # norm over rows (axis 0), shape (1, N)
        xp = tl.abs(x) ** p
        norm = tl.sum(xp, axis=0)
        norm = tl.sqrt(norm)
        norm = tl.maximum(norm, eps)
        out = x / norm[None, :]
    else:
        # norm over columns (axis 1), shape (M, 1)
        xp = tl.abs(x) ** p
        norm = tl.sum(xp, axis=1)
        norm = tl.sqrt(norm)
        norm = tl.maximum(norm, eps)
        out = x / norm[:, None]

    out = tl.where(mask, out, 0.0)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], out, mask=mask)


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
            x,
            out,
            M,
            N,
            self.input_size,
            self.p,
            self.dim,
            self.eps,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )
        return out
