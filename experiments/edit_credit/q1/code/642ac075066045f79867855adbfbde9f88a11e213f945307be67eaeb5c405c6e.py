import torch
import triton
import triton.language as tl


@triton.jit
def _sum_reduce_dim0_kernel(X, Out,
                            M, N,
                            BLOCK_SIZE: tl.constexpr):
    """Reduce a 2D tensor [M, N] over rows (dim 0), one program per column j.

    X is contiguous [M, N]; each program accumulates X[0..M-1, j] into Out[j].
    """
    j = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    base = X + j
    for i in tl.range(0, M, BLOCK_SIZE):
        ptr = base + (i + offs_m) * N
        x = tl.load(ptr, mask=(i + offs_m < M), other=0.0)
        acc += x
    tl.store(Out + j, tl.sum(acc))


@triton.jit
def _sum_reduce_dim1_kernel(X, Out,
                            M, N,
                            BLOCK_SIZE: tl.constexpr):
    """Reduce a 2D tensor [M, N] over columns (dim 1), one program per row i."""
    i = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    base = X + i * N
    for j in tl.range(0, N, BLOCK_SIZE):
        ptr = base + (j + offs_n)
        x = tl.load(ptr, mask=(j + offs_n < N), other=0.0)
        acc += x
    tl.store(Out + i, tl.sum(acc))


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        dim = self.dim
        if x.dim() == 2:
            M, N = x.shape
            if dim == 0:
                out = torch.empty((N,), dtype=x.dtype, device=x.device)
                _sum_reduce_dim0_kernel[(N,)](x, out, M, N, BLOCK_SIZE=128)
                return out
            else:
                out = torch.empty((M,), dtype=x.dtype, device=x.device)
                _sum_reduce_dim1_kernel[(M,)](x, out, M, N, BLOCK_SIZE=128)
                return out
        # Fallback for unexpected rank/shape: compute with torch.
        return torch.clone(torch.sum(x, dim=dim))
