import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sin_kernel(X, Y, OUT,
                         sx, sy,
                         BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr):
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
    mask_i = offs_i < sx
    mask_j = offs_j < sy

    xi = tl.load(X + offs_i, mask=mask_i, other=0.0)   # [BLOCK_I]
    yj = tl.load(Y + offs_j, mask=mask_j, other=0.0)   # [BLOCK_J]

    # separable: out[i, j] = sin(x[i]) + sin(y[j])
    sx_i = tl.sin(xi)                                   # [BLOCK_I]
    sy_j = tl.sin(yj)                                   # [BLOCK_J]
    res = sx_i[:, None] + sy_j[None, :]                 # [BLOCK_I, BLOCK_J]

    optr = OUT + offs_i[:, None] * sy + offs_j[None, :]
    tl.store(optr, res, mask=mask_i[:, None] & mask_j[None, :])


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        sx = x.numel()
        sy = y.numel()
        out = torch.empty((sx, sy), device=x.device, dtype=x.dtype)

        BLOCK_I = 32
        BLOCK_J = 32
        grid = (triton.cdiv(sx, BLOCK_I), triton.cdiv(sy, BLOCK_J))
        _meshgrid_sin_kernel[grid](x, y, out, sx, sy,
                                   BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J)
        return out
