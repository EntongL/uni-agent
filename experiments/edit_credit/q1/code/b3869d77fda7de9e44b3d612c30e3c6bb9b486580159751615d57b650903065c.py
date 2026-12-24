import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sigmoid_kernel(X, Y, Out, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M * N
    m = offs // N
    n = offs % N
    xv = tl.load(X + m, mask=mask)
    yv = tl.load(Y + n, mask=mask)
    combined = xv + yv
    out = tl.sigmoid(combined)
    tl.store(Out + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        M = x.numel()
        N = y.numel()
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        total = M * N
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _meshgrid_sigmoid_kernel[grid](x, y, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
