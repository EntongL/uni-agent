import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sigmoid_kernel(X, Y, Out,
                             nx, ny,
                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < nx
    mask_n = offs_n < ny
    xv = tl.load(X + offs_m, mask=mask_m, other=0.0)
    yv = tl.load(Y + offs_n, mask=mask_n, other=0.0)
    combined = xv[:, None] + yv[None, :]
    out = tl.sigmoid(combined)
    out_ptr = Out + offs_m[:, None] * ny + offs_n[None, :]
    tl.store(out_ptr, out, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        nx = x.shape[0]
        ny = y.shape[0]
        out = torch.empty((nx, ny), device=x.device, dtype=x.dtype)
        BLOCK_M = 64
        BLOCK_N = 64
        grid = (triton.cdiv(nx, BLOCK_M), triton.cdiv(ny, BLOCK_N))
        _meshgrid_sigmoid_kernel[grid](x, y, out, nx, ny,
                                       BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
