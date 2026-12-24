import torch
import triton
import triton.language as tl


@triton.jit
def _count_nonzero_dim0_kernel(X_ptr, COUNT_ptr,
                               M, N,
                               BLOCK_M: tl.constexpr):
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    x_col = tl.load(X_ptr + offs_m * N + pid_n, mask=mask_m, other=0.0)
    cnt = tl.sum((x_col != 0).to(tl.int64))
    tl.store(COUNT_ptr + pid_n, cnt)


@triton.jit
def _mul_count_kernel(X_ptr, COUNT_ptr, OUT_ptr,
                      M, N,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_2d = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x_tile = tl.load(X_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask_2d, other=0.0)
    count_tile = tl.load(COUNT_ptr + offs_n, mask=offs_n < N, other=0)
    result = x_tile * count_tile.to(x_tile.dtype)[None, :]
    tl.store(OUT_ptr + offs_m[:, None] * N + offs_n[None, :], result, mask=mask_2d)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        M, N = x.shape
        count = torch.empty(N, device=x.device, dtype=torch.int64)
        out = torch.empty_like(x)

        BLOCK_M = triton.next_power_of_2(M)
        _count_nonzero_dim0_kernel[(N,)](x, count, M, N, BLOCK_M=BLOCK_M)

        BM, BN = 16, 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _mul_count_kernel[grid](x, count, out, M, N, BLOCK_M=BM, BLOCK_N=BN)

        return out
