import torch
import triton
import triton.language as tl


@triton.jit
def _sum_dim0_kernel(X, OUT, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # Each program reduces a block of columns (along dim 0) into OUT.
    # X is [M, N] row-major, OUT is [N].
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=X.dtype.element_ty)
    for m0 in range(0, M, BLOCK_M):
        base = X + (m0 + offs_m)[:, None] * N + offs_n[None, :]
        row_mask = (m0 + offs_m) < M
        x = tl.load(base, mask=row_mask[:, None] & mask_n[None, :], other=0.0)
        acc += tl.sum(x, 0)
    tl.store(OUT + offs_n, acc, mask=mask_n)


@triton.jit
def _sum_dim1_kernel(X, OUT, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # Each program reduces a block of rows (along dim 1) into OUT.
    # X is [M, N] row-major, OUT is [M].
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    acc = tl.zeros((BLOCK_M,), dtype=X.dtype.element_ty)
    for n0 in range(0, N, BLOCK_N):
        base = X + offs_m[:, None] * N + (n0 + offs_n)[None, :]
        col_mask = (n0 + offs_n) < N
        x = tl.load(base, mask=mask_m[:, None] & col_mask[None, :], other=0.0)
        acc += tl.sum(x, 1)
    tl.store(OUT + offs_m, acc, mask=mask_m)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim
        self.input_shape = tuple(input_shape)

    def forward(self, x):
        dim = self.dim
        M, N = x.shape[0], x.shape[1]
        if dim == 0:
            out = torch.empty((N,), device=x.device, dtype=x.dtype)
            BLOCK_N = 128
            BLOCK_M = 64
            grid = (triton.cdiv(N, BLOCK_N),)
            _sum_dim0_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        else:
            out = torch.empty((M,), device=x.device, dtype=x.dtype)
            BLOCK_M = 64
            BLOCK_N = 128
            grid = (triton.cdiv(M, BLOCK_M),)
            _sum_dim1_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
