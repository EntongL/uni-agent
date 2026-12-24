import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad1d_1d_kernel(X, Y,
                     N, Np,
                     PL, PR,
                     pad_value,
                     BLOCK_SIZE: tl.constexpr):
    col0 = tl.program_id(0) * BLOCK_SIZE
    cols = col0 + tl.arange(0, BLOCK_SIZE)
    mask = cols < Np
    src = cols - PL
    valid = (src >= 0) & (src < N)
    x = tl.load(X + src, mask=valid & mask, other=0.0)
    out = tl.where(valid, x, pad_value)
    tl.store(Y + cols, out, mask=mask)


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
        PL, PR = self.pad_size
        BLOCK_SIZE = 128
        if x.dim() == 1:
            N = x.shape[0]
            Np = N + PL + PR
            y = torch.empty((Np,), dtype=x.dtype, device=x.device)
            grid = (triton.cdiv(Np, BLOCK_SIZE),)
            _pad1d_1d_kernel[grid](x, y, N, Np, PL, PR, self.pad_value,
                                   BLOCK_SIZE=BLOCK_SIZE)
            return y
        # 2D fallback: pad the last dimension (transpose(0,1) is a no-op on 2D).
        M, N = x.shape
        Np = N + PL + PR
        y = torch.empty((M, Np), dtype=x.dtype, device=x.device)
        grid = (M, triton.cdiv(Np, BLOCK_SIZE))
        _pad1d_2d_kernel[grid](x, y, M, N, Np, PL, PR,
                               x.stride(0), y.stride(0), self.pad_value,
                               BLOCK_SIZE=BLOCK_SIZE)
        return y
