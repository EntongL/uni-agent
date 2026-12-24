import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cat_t_kernel(X1, X2, OUT,
                  B, D1, D2, CATDIM,
                  TILE: tl.constexpr):
    row = tl.program_id(0)
    bcol = tl.program_id(1)
    cols = bcol * TILE + tl.arange(0, TILE)
    cb = cols < B
    r = row

    if CATDIM == 1:
        # out[r, b] = x1[b, r] if r < D1 else x2[b, r-D1]
        src1 = tl.load(X1 + bcol * D1 + r, mask=cb & (r < D1), other=0.0)
        src2 = tl.load(X2 + bcol * D2 + (r - D1), mask=cb & (r >= D1), other=0.0)
        val = tl.where(r < D1, src1, src2)
    else:
        # cat_dim == 0
        src1 = tl.load(X1 + r * B + bcol, mask=cb & (r < D1), other=0.0)
        src2 = tl.load(X2 + (r - D1) * B + bcol, mask=cb & (r >= D1), other=0.0)
        val = tl.where(r < D1, src1, src2)

    tl.store(OUT + r * B + cols, val, mask=cb)


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, cat_dim):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        dev = x1.device
        D1 = self.dim1
        D2 = self.dim2
        cd = self.cat_dim
        if cd == 1:
            B = x1.shape[0]
            R = D1 + D2
            x1c = x1.contiguous()
            x2c = x2.contiguous()
        else:
            R = D1 + D2
            B = x1.shape[1]
            x1c = x1.contiguous()
            x2c = x2.contiguous()

        out = torch.empty((R, B), device=dev, dtype=x1.dtype)

        TILE = 32
        grid = (R, triton.cdiv(B, TILE))
        _cat_t_kernel[grid](x1c, x2c, out, B, D1, D2, cd, TILE=TILE)
        return out
