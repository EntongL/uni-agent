import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sin_kernel(X, Y, Out,
                         size_x, size_y,
                         BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr):
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)

    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)

    mask_i = offs_i < size_x
    mask_j = offs_j < size_y
    mask = mask_i[:, None] & mask_j[None, :]

    # grid_x[i, j] = x[i], grid_y[i, j] = y[j]
    xv = tl.load(X + offs_i, mask=mask_i, other=0.0)  # [BLOCK_I]
    yv = tl.load(Y + offs_j, mask=mask_j, other=0.0)  # [BLOCK_J]

    sx = tl.sin(xv)[:, None]  # [BLOCK_I, 1]
    sy = tl.sin(yv)[None, :]  # [1, BLOCK_J]
    res = sx + sy  # [BLOCK_I, BLOCK_J] broadcast

    out_ptrs = Out + offs_i[:, None] * size_y + offs_j[None, :]
    tl.store(out_ptrs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        size_x = x.numel()
        size_y = y.numel()
        out = torch.empty((size_x, size_y), device=x.device, dtype=x.dtype)

        BLOCK_I = 32
        BLOCK_J = 64
        grid = (triton.cdiv(size_x, BLOCK_I), triton.cdiv(size_y, BLOCK_J))
        _meshgrid_sin_kernel[grid](x, y, out, size_x, size_y,
                                   BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J)
        return out
