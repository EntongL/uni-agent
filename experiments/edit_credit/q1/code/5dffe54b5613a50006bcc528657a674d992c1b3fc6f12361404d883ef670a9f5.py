import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sigmoid_kernel(X, Y, Out,
                             NX, NY,
                             BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (NX * NY)
    i = offs // NY
    j = offs % NY
    xv = tl.load(X + i, mask=mask)
    yv = tl.load(Y + j, mask=mask)
    combined = xv + yv
    out = 1.0 / (1.0 + tl.exp(-combined))
    tl.store(Out + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        NX = x.numel()
        NY = y.numel()
        total = NX * NY
        out = torch.empty((NX, NY), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _meshgrid_sigmoid_kernel[grid](x, y, out, NX, NY, BLOCK_SIZE=BLOCK_SIZE)
        return out
