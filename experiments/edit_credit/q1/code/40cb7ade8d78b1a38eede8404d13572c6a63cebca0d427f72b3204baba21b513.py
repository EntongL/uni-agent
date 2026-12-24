import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sigmoid_kernel(
    x_ptr, y_ptr, out_ptr,
    nx, ny,
    BLOCK_NX: tl.constexpr,
    BLOCK_NY: tl.constexpr,
):
    pid_nx = tl.program_id(0)
    pid_ny = tl.program_id(1)

    offs_nx = pid_nx * BLOCK_NX + tl.arange(0, BLOCK_NX)
    offs_ny = pid_ny * BLOCK_NY + tl.arange(0, BLOCK_NY)

    mask_nx = offs_nx < nx
    mask_ny = offs_ny < ny
    mask2d = mask_nx[:, None] & mask_ny[None, :]

    xv = tl.load(x_ptr + offs_nx, mask=mask_nx, other=0.0)
    yv = tl.load(y_ptr + offs_ny, mask=mask_ny, other=0.0)

    # xv[i], yv[j] -> out[i, j] = sigmoid(x[i] + y[j])
    combined = xv[:, None] + yv[None, :]
    val = tl.sigmoid(combined)

    out_offs = offs_nx[:, None] * ny + offs_ny[None, :]
    tl.store(out_ptr + out_offs, val, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        nx = x.shape[0]
        ny = y.shape[0]

        out = torch.empty((nx, ny), device=x.device, dtype=x.dtype)

        BLOCK_NX = 16
        BLOCK_NY = 32

        grid = (triton.cdiv(nx, BLOCK_NX), triton.cdiv(ny, BLOCK_NY))
        _meshgrid_sigmoid_kernel[grid](x, y, out, nx, ny,
                                       BLOCK_NX=BLOCK_NX, BLOCK_NY=BLOCK_NY)
        return out
