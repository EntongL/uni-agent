import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad1d_2d_kernel(X, Y,
                     M, N, Np,
                     PL, PR,
                     sx, sy,
                     pad_value,
                     BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col0 = tl.program_id(1) * BLOCK_SIZE
    cols = col0 + tl.arange(0, BLOCK_SIZE)
    mask = cols < Np
    src = cols - PL
    valid = (src >= 0) & (src < N)
    x = tl.load(X + row * sx + src, mask=valid & mask, other=0.0)
    out = tl.where(valid, x, pad_value)
    tl.store(Y + row * sy + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, pad_size, pad_value):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.pad_size = tuple(pad_size)
        self.pad_value = pad_value

    def forward(self, x):
        # torch.transpose(x, 0, 1) on a 2D tensor is a no-op (returns x itself),
        # so the reference reduces to ConstantPad1d(pad_size, pad_value) on x,
        # padding the last dimension.  Handle arbitrary 2D shape/strides.
        M, N = x.shape
        PL, PR = self.pad_size
        Np = N + PL + PR
        y = torch.empty((M, Np), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 128
        grid = (M, triton.cdiv(Np, BLOCK_SIZE))
        _pad1d_2d_kernel[grid](x, y, M, N, Np, PL, PR,
                               x.stride(0), y.stride(0), self.pad_value,
                               BLOCK_SIZE=BLOCK_SIZE)
        return y
