import torch
import triton
import triton.language as tl


@triton.jit
def _log_transpose_kernel(X, Y, M, N, BLOCK_SIZE: tl.constexpr):
    # X is (M, N). Y is (N, M). Y[j, i] = log(X[i, j])
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    i = offs // N
    j = offs % N
    mask = offs < M * N
    x = tl.load(X + offs, mask=mask)
    y = tl.log(x)
    # output index for Y[j, i] where Y has shape (N, M)
    out_idx = j * M + i
    tl.store(Y + out_idx, y, mask=mask)


@triton.jit
def _log_identity_kernel(X, Y, TOTAL, BLOCK_SIZE: tl.constexpr):
    # Elementwise: Y = log(X)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < TOTAL
    x = tl.load(X + offs, mask=mask)
    y = tl.log(x)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_expr):
        super().__init__()
        self.einsum_expr = einsum_expr

    def forward(self, x):
        expr = self.einsum_expr
        lhs, rhs = expr.split("->")
        lhs = lhs.replace(" ", "")
        rhs = rhs.replace(" ", "")
        ndim = x.dim()
        shape = x.shape

        # Case: pure transpose "ab->ba" (or "ij->ji")
        if ndim == 2 and len(lhs) == 2 and lhs[0] != lhs[1] and rhs == lhs[1] + lhs[0]:
            M, N = shape
            y = torch.empty((N, M), device=x.device, dtype=x.dtype)
            total = M * N
            BLOCK_SIZE = 1024
            grid = (triton.cdiv(total, BLOCK_SIZE),)
            _log_transpose_kernel[grid](x, y, M, N, BLOCK_SIZE=BLOCK_SIZE)
            return y

        # Case: identity-ish "ab->ab"
        if rhs == lhs:
            y = torch.empty_like(x)
            total = x.numel()
            BLOCK_SIZE = 1024
            grid = (triton.cdiv(total, BLOCK_SIZE),)
            _log_identity_kernel[grid](x, y, total, BLOCK_SIZE=BLOCK_SIZE)
            return y

        # Fallback for other einsum expressions
        y = torch.log(x)
        y = torch.einsum(self.einsum_expr, y)
        return y
