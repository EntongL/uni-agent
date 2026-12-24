import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sigmoid_kernel(X, Y, OUT,
                             M, N,
                             BLOCK_M: tl.constexpr,
                             BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    xv = tl.load(X + offs_m, mask=mask_m, other=0.0)
    yv = tl.load(Y + offs_n, mask=mask_n, other=0.0)

    combined = xv[:, None] + yv[None, :]
    out = tl.sigmoid(combined)

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        M = x.shape[0]
        N = y.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _meshgrid_sigmoid_kernel[grid](x, y, out, M, N,
                                       BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
