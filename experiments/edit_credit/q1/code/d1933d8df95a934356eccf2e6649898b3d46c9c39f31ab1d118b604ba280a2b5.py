import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sigmoid_kernel(x_ptr, y_ptr, out_ptr,
                             Nx, Ny,
                             BLOCK_NX: tl.constexpr, BLOCK_NY: tl.constexpr):
    pid_ny = tl.program_id(0)
    pid_nx = tl.program_id(1)

    offs_ny = pid_ny * BLOCK_NY + tl.arange(0, BLOCK_NY)
    offs_nx = pid_nx * BLOCK_NX + tl.arange(0, BLOCK_NX)

    mask_ny = offs_ny < Ny
    mask_nx = offs_nx < Nx
    mask = mask_ny[:, None] & mask_nx[None, :]

    # row index i (len Ny): reference out[i, j] = sigmoid(x[i] + y[j])
    # x contributes along the first axis (rows), y along the second (cols)
    gx = tl.load(x_ptr + offs_ny, mask=mask_ny, other=0.0)[:, None]
    gy = tl.load(y_ptr + offs_nx, mask=mask_nx, other=0.0)[None, :]

    combined = gx + gy
    out = tl.sigmoid(combined)

    out_offs = offs_ny[:, None] * Ny + offs_nx[None, :]
    tl.store(out_ptr + out_offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        Nx = x.shape[0]
        Ny = y.shape[0]
        out = torch.empty((Nx, Ny), device=x.device, dtype=x.dtype)

        BLOCK_NX = 32
        BLOCK_NY = 32
        grid = (triton.cdiv(Nx, BLOCK_NX), triton.cdiv(Ny, BLOCK_NY))
        _meshgrid_sigmoid_kernel[grid](x, y, out, Nx, Ny,
                                       BLOCK_NX=BLOCK_NX, BLOCK_NY=BLOCK_NY)
        return out
