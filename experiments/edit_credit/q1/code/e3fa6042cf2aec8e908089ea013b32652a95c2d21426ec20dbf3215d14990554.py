import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad1d_kernel(X, Y, C, L, BLK: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    blk = tl.program_id(2)

    row0 = b * C + c
    Lp4 = L + 4
    yrow = Y + row0 * Lp4
    xrow = X + row0 * L

    off = blk * BLK + tl.arange(0, BLK)
    m = off < Lp4
    src = off - 2
    sm = m & (off >= 2) & (off < L + 2)
    v = tl.load(xrow + src, mask=sm, other=0.0)
    v = tl.maximum(v, 0.0)
    tl.store(yrow + off, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.C = in_channels
        self.L = 256

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, L = x.shape
        Lp4 = L + 4
        y = torch.empty((B, C, Lp4), device=x.device, dtype=x.dtype)
        BLK = 128
        nb = (Lp4 + BLK - 1) // BLK
        _relu_pad1d_kernel[(B, C, nb)](x, y, C, L, BLK=BLK)
        return y
