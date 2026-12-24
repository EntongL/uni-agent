import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu(x):
    return x * tl.sigmoid(x)


@triton.jit
def _meshgrid_silu_kernel(x_ptr, y_ptr, out_ptr,
                          SX, SY,
                          BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < SX
    mask_n = offs_n < SY
    mask2d = mask_m[:, None] & mask_n[None, :]

    x_val = tl.load(x_ptr + offs_m, mask=mask_m, other=0.0)
    y_val = tl.load(y_ptr + offs_n, mask=mask_n, other=0.0)

    sx = _silu(x_val)
    sy = _silu(y_val)

    out = sx[:, None] + sy[None, :]

    out_offs = offs_m[:, None] * SY + offs_n[None, :]
    tl.store(out_ptr + out_offs, out, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        SX = x.numel()
        SY = y.numel()
        out = torch.empty((SX, SY), dtype=x.dtype, device=x.device)

        BLOCK_M = 32
        BLOCK_N = 32

        grid = (triton.cdiv(SX, BLOCK_M), triton.cdiv(SY, BLOCK_N))
        _meshgrid_silu_kernel[grid](
            x, y, out, SX, SY,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
