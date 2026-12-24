import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_normalize_kernel(
    x_ptr, out_ptr,
    M, N,
    diag, p, dim, eps,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    ptrs = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(ptrs, mask=mask2d, other=0.0)

    # triu with diagonal: keep element when (n - m) >= diag
    keep = (offs_n[None, :] - offs_m[:, None]) >= diag
    x = tl.where(keep & mask2d, x, 0.0)

    xp = tl.abs(x)
    xp = tl.where(mask2d, xp, 0.0)
    if p == 2:
        term = xp * xp
    elif p == 1:
        term = xp
    else:
        term = tl.exp(p * tl.log(xp + 1e-30))

    if dim == 0:
        # normalize along rows (M axis)
        s = tl.sum(term, axis=0)
        denom = tl.sqrt(s + eps)
        denom = tl.where(denom > 0, denom, 1.0)
        out = x / denom[None, :]
    else:
        # normalize along columns (N axis)
        s = tl.sum(term, axis=1)
        denom = tl.sqrt(s + eps)
        denom = tl.where(denom > 0, denom, 1.0)
        out = x / denom[:, None]

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out, mask=mask2d)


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
            x, out, M, N,
            self.input_size, self.p, self.dim, self.eps,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
