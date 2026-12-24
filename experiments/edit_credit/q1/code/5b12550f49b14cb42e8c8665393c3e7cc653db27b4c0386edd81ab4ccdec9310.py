import torch
import triton
import triton.language as tl


@triton.jit
def _sum_dim0_kernel(x_ptr, out_ptr,
                     M, N,
                     BLOCK_M: tl.constexpr,
                     BLOCK_N: tl.constexpr):
    # x is [M, N] row-major contiguous; out is [N]
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    ptrs = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(ptrs, mask=mask, other=0.0)
    acc = tl.sum(x, axis=0)
    out_mask = offs_n < N
    tl.store(out_ptr + offs_n, acc, mask=out_mask)


@triton.jit
def _sum_dim1_kernel(x_ptr, out_ptr,
                     M, N,
                     BLOCK_M: tl.constexpr,
                     BLOCK_N: tl.constexpr):
    # x is [M, N] row-major contiguous; out is [M]
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    ptrs = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(ptrs, mask=mask, other=0.0)
    acc = tl.sum(x, axis=1)
    out_mask = offs_m < M
    tl.store(out_ptr + offs_m, acc, mask=out_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim
        self.M = int(input_shape[0])
        self.N = int(input_shape[1])

    def forward(self, x):
        M, N = self.M, self.N
        x = x.contiguous()
        if self.dim == 0:
            out = torch.empty((N,), device=x.device, dtype=x.dtype)
            BLOCK_N = 32
            BLOCK_M = min(triton.next_power_of_2(M), 64)
            grid = (triton.cdiv(N, BLOCK_N),)
            _sum_dim0_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        else:
            out = torch.empty((M,), device=x.device, dtype=x.dtype)
            BLOCK_M = 1
            BLOCK_N = min(triton.next_power_of_2(N), 128)
            grid = (triton.cdiv(M, BLOCK_M),)
            _sum_dim1_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
