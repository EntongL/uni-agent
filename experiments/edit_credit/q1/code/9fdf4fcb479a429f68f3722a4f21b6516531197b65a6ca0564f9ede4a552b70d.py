import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sigmoid_kernel(x_ptr, y_ptr, out_ptr,
                             NX, NY,
                             BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr):
    pi = tl.program_id(0)
    pj = tl.program_id(1)

    offs_i = pi * BLOCK_I + tl.arange(0, BLOCK_I)
    offs_j = pj * BLOCK_J + tl.arange(0, BLOCK_J)

    mask_i = offs_i < NX
    mask_j = offs_j < NY

    xv = tl.load(x_ptr + offs_i, mask=mask_i, other=0.0)
    yv = tl.load(y_ptr + offs_j, mask=mask_j, other=0.0)

    combined = xv[:, None] + yv[None, :]
    res = tl.sigmoid(combined)

    out_ptrs = out_ptr + offs_i[:, None] * NY + offs_j[None, :]
    tl.store(out_ptrs, res, mask=mask_i[:, None] & mask_j[None, :])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        NX = x.numel()
        NY = y.numel()
        out = torch.empty((NX, NY), device=x.device, dtype=x.dtype)

        BLOCK_I = 16
        BLOCK_J = 64
        grid = (triton.cdiv(NX, BLOCK_I), triton.cdiv(NY, BLOCK_J))
        _meshgrid_sigmoid_kernel[grid](x, y, out, NX, NY,
                                       BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J)
        return out
