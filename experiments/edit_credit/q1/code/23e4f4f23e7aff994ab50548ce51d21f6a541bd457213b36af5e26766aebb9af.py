import torch
import triton
import triton.language as tl


@triton.jit
def _sum_dim0_kernel(x_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    # Each program reduces one output element: out[j] = sum over m of x[m, j]
    j = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_SIZE)
    total = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_ty)
    for base in range(0, M, BLOCK_SIZE):
        cur = base + offs_m
        mask = cur < M
        vals = tl.load(x_ptr + cur * N + j, mask=mask, other=0.0)
        total += vals
    tl.store(out_ptr + j, tl.sum(total, 0))


@triton.jit
def _sum_dim1_kernel(x_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    # Each program reduces one output element: out[i] = sum over j of x[i, j]
    i = tl.program_id(0)
    offs_j = tl.arange(0, BLOCK_SIZE)
    total = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_ty)
    for base in range(0, N, BLOCK_SIZE):
        cur = base + offs_j
        mask = cur < N
        vals = tl.load(x_ptr + i * N + cur, mask=mask, other=0.0)
        total += vals
    tl.store(out_ptr + i, tl.sum(total, 0))


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        dim = self.dim
        x2 = x.contiguous()
        shape = x2.shape
        M = shape[0]
        N = shape[1]

        if dim == 0:
            out = torch.empty((N,), dtype=x2.dtype, device=x2.device)
            BLOCK_SIZE = 64
            grid = (N,)
            _sum_dim0_kernel[grid](x2, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        else:
            out = torch.empty((M,), dtype=x2.dtype, device=x2.device)
            BLOCK_SIZE = 128
            grid = (M,)
            _sum_dim1_kernel[grid](x2, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
