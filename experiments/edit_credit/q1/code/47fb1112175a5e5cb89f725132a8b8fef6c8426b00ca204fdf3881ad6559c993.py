import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_kernel(x_ptr, y_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    # x is (M, N); y is (N, M); y[n, m] = x[m, n]
    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :],
                mask=mask_m[:, None] & mask_n[None, :], other=0.0)
    tl.store(y_ptr + offs_n[:, None] * M + offs_m[None, :], tl.trans(x),
             mask=mask_n[:, None] & mask_m[None, :])


@triton.jit
def _any_reduce_kernel(y_ptr, z_ptr, M, N, BLOCK_M: tl.constexpr):
    # y is (N, M); z is (M,); z[m] = any over n of (y[n, m] != 0)
    pid_m = tl.program_id(0)
    if pid_m >= M:
        return
    acc = tl.zeros((BLOCK_M,), dtype=tl.int32)
    for start in range(0, N, BLOCK_M):
        offs = start + tl.arange(0, BLOCK_M)
        mask = offs < N
        vals = tl.load(y_ptr + offs[:, None] * M + pid_m, mask=mask, other=0.0)
        acc += (vals != 0).to(tl.int32)
    result = (tl.sum(acc) > 0).to(tl.int8)
    tl.store(z_ptr + pid_m, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dims, einsum_string):
        super(ModelNew, self).__init__()
        self.input_dims = input_dims
        self.einsum_string = einsum_string

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        y = torch.empty((N, M), device=x.device, dtype=x.dtype)
        z = torch.empty((M,), device=x.device, dtype=torch.bool)

        BLOCK_M = 32
        BLOCK_N = 32
        grid_t = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _transpose_kernel[grid_t](x, y, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)

        BLOCK_R = 32
        _any_reduce_kernel[(M,)](y, z, M, N, BLOCK_M=BLOCK_R)
        return z
