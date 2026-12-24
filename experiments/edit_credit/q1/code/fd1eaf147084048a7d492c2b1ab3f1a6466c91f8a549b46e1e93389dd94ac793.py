import torch
import triton
import triton.language as tl


@triton.jit
def _sum_dim0(x_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    """Sum a 2D (M, N) tensor along dim 0 -> out (N,). One program per column block."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for m in range(M):
        xptr = x_ptr + m * N + offs
        col = tl.load(xptr, mask=offs < N)
        acc += col
    tl.store(out_ptr + offs, acc, mask=offs < N)


@triton.jit
def _sum_dim1(x_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    """Sum a 2D (M, N) tensor along dim 1 -> out (M,). One program per row block."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for n in range(N):
        xptr = x_ptr + offs * N + n
        row = tl.load(xptr, mask=offs < M)
        acc += row
    tl.store(out_ptr + offs, acc, mask=offs < M)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous().to(torch.float32)
        shape = list(x.shape)
        if len(shape) == 1:
            M = 1
            N = int(shape[0])
        else:
            M = int(shape[0])
            N = int(shape[1])
        BLOCK_SIZE = 256
        out = torch.empty((N,), device=x.device, dtype=torch.float32)
        if self.dim == 0:
            grid = int(triton.cdiv(N, BLOCK_SIZE))
            _sum_dim0[grid](x, out, M, N, BLOCK_SIZE)
        else:
            grid = int(triton.cdiv(M, BLOCK_SIZE))
            _sum_dim1[grid](x, out, M, N, BLOCK_SIZE)
        return out
