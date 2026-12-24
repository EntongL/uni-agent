import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_kernel(x_ptr, out_ptr,
                             M, N,
                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # output[m, n] = sum_{k=0..n} x[k, m]  (transposed then cumsum along out dim1)
    # read x at [k=offs_n, m=offs_m]
    ptrs = x_ptr + offs_n[:, None] * M + offs_m[None, :]
    mask_n = offs_n < N
    mask_m = offs_m < M
    mask = mask_n[:, None] & mask_m[None, :]
    val = tl.load(ptrs, mask=mask, other=0.0)

    cum = tl.cumsum(val, axis=0)  # shape [BLOCK_N, BLOCK_M]

    optrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(optrs, tl.trans(cum), mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[self.dim2]  # number of source columns = cumsum length
        M = x.shape[self.dim1]  # number of source rows
        out = torch.empty((N, M), device=x.device, dtype=x.dtype)

        BLOCK_N = 32
        BLOCK_M = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _transpose_cumsum_kernel[grid](x, out, M, N,
                                       BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [0, 1]
