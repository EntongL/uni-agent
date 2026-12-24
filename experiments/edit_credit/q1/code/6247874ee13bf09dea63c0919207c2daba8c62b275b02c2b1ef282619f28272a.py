import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_where_flat_kernel(X, Y, numel, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    xr = tl.maximum(x, 0.0)
    tl.store(Y + offs, tl.where(xr > 0.5, xr, xr * 2.0))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        shape = x.shape
        x_flat = x.reshape(-1)
        numel = x_flat.numel()
        BLOCK_SIZE = 4096
        nprog = (numel + BLOCK_SIZE - 1) // BLOCK_SIZE
        yf = torch.empty_like(x_flat)
        _relu_where_flat_kernel[(nprog,)](x_flat, yf, numel, BLOCK_SIZE=BLOCK_SIZE)
        return yf.reshape(shape)
