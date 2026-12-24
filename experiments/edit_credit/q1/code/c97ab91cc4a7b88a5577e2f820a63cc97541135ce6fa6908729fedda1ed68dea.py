import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_kernel(x_ptr, y_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs // N
    n = offs % N
    mask = offs < (M * N)
    xv = tl.load(x_ptr + m, mask=mask)
    yv = tl.load(y_ptr + n, mask=mask)
    sx = xv * tl.sigmoid(xv)
    sy = yv * tl.sigmoid(yv)
    tl.store(out_ptr + offs, sx + sy, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.M = size_x
        self.N = size_y

    def forward(self, x, y):
        M = x.numel()
        N = y.numel()
        x = x.reshape(-1)
        y = y.reshape(-1)
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        total = M * N
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _silu_kernel[grid](x, y, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
