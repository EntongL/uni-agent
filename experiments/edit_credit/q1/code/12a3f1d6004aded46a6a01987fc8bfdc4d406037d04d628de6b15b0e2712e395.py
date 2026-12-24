import torch
import triton
import triton.language as tl


@triton.jit
def _count_nonzero_dim0_kernel(X_ptr, Count_ptr,
                                M, N,
                                BLOCK_M: tl.constexpr):
    col = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    x_ptrs = X_ptr + offs_m * N + col
    x_vals = tl.load(x_ptrs, mask=mask_m, other=0.0)
    nonzero = (x_vals != 0).to(tl.int32)
    count = tl.sum(nonzero, axis=0)
    tl.store(Count_ptr + col, count)


@triton.jit
def _count_nonzero_dim1_kernel(X_ptr, Count_ptr,
                                M, N,
                                BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    x_ptrs = X_ptr + row * N + offs_n
    x_vals = tl.load(x_ptrs, mask=mask_n, other=0.0)
    nonzero = (x_vals != 0).to(tl.int32)
    count = tl.sum(nonzero, axis=0)
    tl.store(Count_ptr + row, count)


@triton.jit
def _mul_bcast_dim0_kernel(X_ptr, Count_ptr, Res_ptr,
                           M, N,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_2d = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x_vals = tl.load(X_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask_2d, other=0.0)
    c_vals = tl.load(Count_ptr + offs_n, mask=offs_n < N, other=0)
    res = x_vals * c_vals[None, :].to(x_vals.dtype)
    tl.store(Res_ptr + offs_m[:, None] * N + offs_n[None, :], res, mask=mask_2d)


@triton.jit
def _mul_bcast_dim1_kernel(X_ptr, Count_ptr, Res_ptr,
                           M, N,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_2d = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x_vals = tl.load(X_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask_2d, other=0.0)
    c_vals = tl.load(Count_ptr + offs_m, mask=offs_m < M, other=0)
    res = x_vals * c_vals[:, None].to(x_vals.dtype)
    tl.store(Res_ptr + offs_m[:, None] * N + offs_n[None, :], res, mask=mask_2d)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        M, N = x.shape[0], x.shape[1]
        dim = self.input_shape
        device = x.device

        if dim == 0:
            count = torch.empty(N, device=device, dtype=torch.int32)
            BLOCK_M = triton.next_power_of_2(M)
            _count_nonzero_dim0_kernel[(N,)](x, count, M, N, BLOCK_M=BLOCK_M)
            res = torch.empty_like(x)
            BM, BN = 16, 16
            grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
            _mul_bcast_dim0_kernel[grid](x, count, res, M, N, BLOCK_M=BM, BLOCK_N=BN)
        else:
            count = torch.empty(M, device=device, dtype=torch.int32)
            BLOCK_N = triton.next_power_of_2(N)
            _count_nonzero_dim1_kernel[(M,)](x, count, M, N, BLOCK_N=BLOCK_N)
            res = torch.empty_like(x)
            BM, BN = 16, 16
            grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
            _mul_bcast_dim1_kernel[grid](x, count, res, M, N, BLOCK_M=BM, BLOCK_N=BN)

        return res
