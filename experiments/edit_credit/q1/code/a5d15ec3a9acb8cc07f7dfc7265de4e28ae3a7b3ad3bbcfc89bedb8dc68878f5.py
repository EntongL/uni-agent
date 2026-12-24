import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sigmoid_kernel(x_ptr, y_ptr, out_ptr,
                             N, M,
                             BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    mask_n = offs_n < N
    mask_m = offs_m < M
    mask = mask_n[:, None] & mask_m[None, :]

    xv = tl.load(x_ptr + offs_m, mask=mask_m, other=0.0)
    yv = tl.load(y_ptr + offs_n, mask=mask_n, other=0.0)

    # combined via 2D broadcast; sigmoid via elementwise-constant 1/(1+exp(-c))
    combined = yv[:, None] + xv[None, :]
    e = tl.exp(-combined)
    res = tl.div_rn(1.0, 1.0 + e)

    optr = out_ptr + offs_n[:, None] * M + offs_m[None, :]
    tl.store(optr, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        N = x.shape[0]  # len(x) -> columns (dim 1)
        M = y.shape[0]  # len(y) -> rows (dim 0)
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BLOCK_N = 32
        BLOCK_M = 32
        grid = (triton.cdiv(M, BLOCK_N), triton.cdiv(N, BLOCK_M))
        _meshgrid_sigmoid_kernel[grid](x, y, out, N, M,
                                       BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M)
        return out
