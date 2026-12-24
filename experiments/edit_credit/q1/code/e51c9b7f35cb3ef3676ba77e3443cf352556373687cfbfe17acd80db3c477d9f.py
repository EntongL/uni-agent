import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_kernel(X, Y, SX, SY, N, M,
                 BLK_N: tl.constexpr, BLK_M: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_n = pid_n * BLK_N + tl.arange(0, BLK_N)
    offs_m = pid_m * BLK_M + tl.arange(0, BLK_M)
    mask_n = offs_n < N
    mask_m = offs_m < M
    xv = tl.load(X + offs_n, mask=mask_n, other=0.0)
    yv = tl.load(Y + offs_m, mask=mask_m, other=0.0)
    sx = xv * tl.sigmoid(xv)
    sy = yv * tl.sigmoid(yv)
    tl.store(SX + offs_n, sx, mask=mask_n)
    tl.store(SY + offs_m, sy, mask=mask_m)


@triton.jit
def _outer_sum_kernel(SX, SY, OUT, N, M,
                      BLK_N: tl.constexpr, BLK_M: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_n = pid_n * BLK_N + tl.arange(0, BLK_N)
    offs_m = pid_m * BLK_M + tl.arange(0, BLK_M)
    mask_n = offs_n < N
    mask_m = offs_m < M
    sx = tl.load(SX + offs_n, mask=mask_n, other=0.0)
    sy = tl.load(SY + offs_m, mask=mask_m, other=0.0)
    res = sx[:, None] + sy[None, :]
    optr = OUT + offs_n[:, None] * M + offs_m[None, :]
    tl.store(optr, res, mask=mask_n[:, None] & mask_m[None, :])


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        N = x.shape[0]
        M = y.shape[0]
        dev = x.device
        sx = torch.empty(N, dtype=x.dtype, device=dev)
        sy = torch.empty(M, dtype=y.dtype, device=dev)
        out = torch.empty((N, M), dtype=x.dtype, device=dev)

        _silu_kernel[(1, 1)](x, y, sx, sy, N, M, BLK_N=1024, BLK_M=1024)

        BLK_N = 64
        BLK_M = 64
        grid = (triton.cdiv(N, BLK_N), triton.cdiv(M, BLK_M))
        _outer_sum_kernel[grid](sx, sy, out, N, M, BLK_N=BLK_N, BLK_M=BLK_M)
        return out
