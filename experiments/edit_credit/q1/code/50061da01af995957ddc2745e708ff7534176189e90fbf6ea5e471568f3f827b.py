import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sigmoid_kernel(X, Y, OUT, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (M * N)
    i = offs // N
    j = offs % N
    x_val = tl.load(X + i, mask=mask)
    y_val = tl.load(Y + j, mask=mask)
    combined = x_val + y_val
    result = tl.sigmoid(combined)
    tl.store(OUT + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        M = x.shape[0]
        N = y.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 256
        total = M * N
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _meshgrid_sigmoid_kernel[grid](x, y, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
