import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sigmoid_kernel(x_ptr, y_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (M * N)
    row = offs // N
    col = offs % N
    xv = tl.load(x_ptr + col, mask=mask)
    yv = tl.load(y_ptr + row, mask=mask)
    s = tl.sigmoid(xv + yv)
    tl.store(out_ptr + offs, s, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        M = x.shape[0]
        N = y.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        total = M * N
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _meshgrid_sigmoid_kernel[grid](x, y, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
