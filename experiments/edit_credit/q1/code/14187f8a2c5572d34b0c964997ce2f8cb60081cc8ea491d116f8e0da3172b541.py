import torch
import triton
import triton.language as tl


@triton.jit
def _sum_dim0_kernel(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """Sum over dim 0. x: (M, N) row-major, out: (N,). pid -> column block."""
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    mask_n = offs_n < N
    x_ptrs = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    x_mask = mask_m[:, None] & mask_n[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    x = tl.load(x_ptrs, mask=x_mask, other=0.0)
    acc = x
    out = tl.sum(acc, 0)
    tl.store(out_ptr + offs_n, out, mask=mask_n)


@triton.jit
def _sum_dim1_kernel(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """Sum over dim 1. x: (M, N) row-major, out: (M,). pid -> row block."""
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    x_ptrs = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    x_mask = mask_m[:, None] & mask_n[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    x = tl.load(x_ptrs, mask=x_mask, other=0.0)
    acc = x
    out = tl.sum(acc, 1)
    tl.store(out_ptr + offs_m, out, mask=mask_m)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim
        self.M = int(input_shape[0])
        self.N = int(input_shape[1])

    def forward(self, x):
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((M,) if self.dim == 1 else (N,), device=x.device, dtype=x.dtype)

        if self.dim == 1:
            BLOCK_M = min(triton.next_power_of_2(M), 128)
            BLOCK_N = triton.next_power_of_2(N)
            grid = (triton.cdiv(M, BLOCK_M),)
            _sum_dim1_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        else:
            BLOCK_N = min(triton.next_power_of_2(N), 128)
            BLOCK_M = triton.next_power_of_2(M)
            grid = (triton.cdiv(N, BLOCK_N),)
            _sum_dim0_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
