import torch
import triton
import triton.language as tl


@triton.jit
def _sum_dim0(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    """Sum a 2D (M, N) tensor along dim 0 -> out (N,)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_ty)
    for m in range(0, N):
        xptr = x_ptr + m * N + offs
        mask = offs < N
        val = tl.load(xptr, mask=mask)
        col += val
    tl.store(out_ptr + offs, col, mask=offs < N)


@triton.jit
def _sum_dim1(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    """Sum a 2D (N, N) tensor along dim 1 -> out (N,)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_ty)
    for n in range(0, N):
        xptr = x_ptr + offs * N + n
        mask = offs < N
        val = tl.load(xptr, mask=mask)
        row += val
    tl.store(out_ptr + offs, row, mask=offs < N)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous().to(torch.float32)
        shape = list(x.shape)
        N = shape[-1]
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        out = torch.empty((N,), device=x.device, dtype=torch.float32)
        if self.dim == 0:
            _sum_dim0[(grid,)](x, out, N, BLOCK_SIZE)
        else:
            _sum_dim1[(grid,)](x, out, N, BLOCK_SIZE)
        return out
