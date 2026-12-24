import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu(x):
    return x * tl.sigmoid(x)


@triton.jit
def _meshgrid_silu_kernel(
    x_ptr, y_ptr, out_ptr,
    size_x, size_y,
    BLOCK_I: tl.constexpr,
    BLOCK_J: tl.constexpr,
):
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)

    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)

    mask_i = offs_i < size_x
    mask_j = offs_j < size_y

    xv = tl.load(x_ptr + offs_i, mask=mask_i, other=0.0)
    yv = tl.load(y_ptr + offs_j, mask=mask_j, other=0.0)

    sx = _silu(xv)
    sy = _silu(yv)

    vals = sx[:, None] + sy[None, :]

    out_ptrs = out_ptr + offs_i[:, None] * size_y + offs_j[None, :]
    mask = mask_i[:, None] & mask_j[None, :]
    tl.store(out_ptrs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        size_x = x.shape[0]
        size_y = y.shape[0]
        out = torch.empty((size_x, size_y), device=x.device, dtype=x.dtype)

        BLOCK_I = 16
        BLOCK_J = 64

        grid = (triton.cdiv(size_x, BLOCK_I), triton.cdiv(size_y, BLOCK_J))
        _meshgrid_silu_kernel[grid](x, y, out, size_x, size_y,
                                    BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J)
        return out
