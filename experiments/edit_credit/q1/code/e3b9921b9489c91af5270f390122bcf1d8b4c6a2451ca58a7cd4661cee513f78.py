import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad1d_kernel(X, Y,
                  M, N, Np,
                  PL, PR,
                  pad_value,
                  BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col0 = tl.program_id(1) * BLOCK_SIZE
    cols = col0 + tl.arange(0, BLOCK_SIZE)
    mask = cols < Np
    src = cols - PL
    valid = (src >= 0) & (src < N)
    x = tl.load(X + row * N + src, mask=valid & mask, other=0.0)
    out = tl.where(valid, x, pad_value)
    tl.store(Y + row * Np + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, pad_size, pad_value):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.pad_size = tuple(pad_size)
        self.pad_value = pad_value

    def forward(self, x):
        x = torch.transpose(x, self.dim1, self.dim2)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        M, N = x.shape
        PL, PR = self.pad_size
        Np = N + PL + PR
        y = torch.empty((M, Np), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 128
        grid = (M, triton.cdiv(Np, BLOCK_SIZE))
        _pad1d_kernel[grid](x, y, M, N, Np, PL, PR, self.pad_value,
                            BLOCK_SIZE=BLOCK_SIZE)
        if x.dim() == 1:
            y = y.squeeze(0)
        return y
