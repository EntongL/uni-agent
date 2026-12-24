import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu(x):
    return x * tl.sigmoid(x)


@triton.jit
def _meshgrid_silu_kernel(X, Y, Out, XN, YN, BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr):
    pid_x = tl.program_id(0)
    pid_y = tl.program_id(1)
    offs_x = pid_x * BLOCK_X + tl.arange(0, BLOCK_X)
    offs_y = pid_y * BLOCK_Y + tl.arange(0, BLOCK_Y)
    mask_x = offs_x < XN
    mask_y = offs_y < YN
    x = tl.load(X + offs_x, mask=mask_x)
    y = tl.load(Y + offs_y, mask=mask_y)
    sx = _silu(x)
    sy = _silu(y)
    # out[i, j] = silu(x[i]) + silu(y[j])
    out = sx[:, None] + sy[None, :]
    optr = Out + offs_x[:, None] * YN + offs_y[None, :]
    tl.store(optr, out, mask=mask_x[:, None] & mask_y[None, :])


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        XN = x.shape[0]
        YN = y.shape[0]
        out = torch.empty((XN, YN), dtype=x.dtype, device=x.device)
        BLOCK_X = 64
        BLOCK_Y = 64
        grid = (triton.cdiv(XN, BLOCK_X), triton.cdiv(YN, BLOCK_Y))
        _meshgrid_silu_kernel[grid](x, y, out, XN, YN, BLOCK_X, BLOCK_Y)
        return out
