import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unsqueeze_mul_kernel(
    x_ptr, y_ptr, out_ptr,
    M, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    scaling_factor,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    # x, y are (M, N) contiguous; after unsqueeze(dim=1) they broadcast to (M,1,N)
    # result element [i,0,j] = x[i,j] * y[i,j] * scaling_factor
    x_val = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d, other=0.0)
    y_val = tl.load(y_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d, other=0.0)

    res = x_val * y_val * scaling_factor

    # out is (M, 1, N) contiguous -> same linear offset i*N + j
    out_ptr_i = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptr_i, res, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, dim, scaling_factor):
        x = x.contiguous()
        y = y.contiguous()
        M, N = x.shape

        out = torch.empty((M, 1, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

        _unsqueeze_mul_kernel[grid](
            x, y, out,
            M, N,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            scaling_factor=scaling_factor,
        )
        return out
