import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nansum_row_kernel(X, O, R, RB, BB: tl.constexpr):
    r = tl.program_id(0)
    b0 = r * RB
    acc = tl.zeros((BB,), dtype=tl.float32)
    for k in tl.static_range(RB):
        cols = b0 + k * BB + tl.arange(0, BB)
        v = tl.load(X + cols, mask=cols < R, other=0.0)
        acc += tl.where(v != v, 0.0, v)
    tl.store(O + r, tl.sum(acc))


class ModelNew(nn.Module):
    def __init__(self, axis):
        super().__init__()
        self.axis = axis

    def forward(self, x):
        axis = self.axis
        nd = x.dim()
        ax = axis if axis >= 0 else axis + nd
        shp = tuple(int(t) for t in x.shape)
        R = shp[ax]
        B = 256
        RB = triton.cdiv(R, B)
        out_flat = torch.empty(RB, dtype=x.dtype, device=x.device)
        _nansum_row_kernel[(RB,)](x, out_flat, R, RB, BB=B)
        out_row = out_flat.reshape((RB,) + shp[:ax])
        if ax == nd - 1:
            return out_row.permute(tuple(range(1, nd)) + (0,))
        if ax == 0:
            return out_row
        head = ax
        return out_row.permute((0,) + tuple(range(2, nd)) + (1,))
