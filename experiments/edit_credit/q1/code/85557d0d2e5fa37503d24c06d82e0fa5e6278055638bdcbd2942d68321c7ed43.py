import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_mul(xp, mp, op, B, BH, BW, H, W, T,
                   D0: tl.constexpr, D1: tl.constexpr,
                   BHc: tl.constexpr, BWc: tl.constexpr, Tc: tl.constexpr):
    pid = tl.program_id(0)
    i = tl.arange(0, Tc)
    t = i * Tc
    for s in range(0, tl.cdiv(H * W, Tc)):
        lin = t + s * Tc
        msk = lin < H * W
        h = lin // W
        w = lin % W
        # D0/D1: permuted index pairs (h, w)
        if D0 == 0 and D1 == 1:
            ih, iw = h, w
        elif D0 == 1 and D1 == 2:
            ih, iw = h, w
        elif D0 == 2 and D1 == 1:
            ih, iw = w, h
        else:
            ih, iw = h, w
        v = tl.load(xp + ih * BW + iw, mask=msk, other=0)
        mval = tl.load(mp + w * H + h, mask=msk, other=0)
        tl.store(op + w * H + h, v * mval, mask=msk)


class ModelNew(nn.Module):
    def __init__(self, dim0, dim1, multiply_shape):
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1
        self.multiply_tensor = nn.Parameter(torch.randn(multiply_shape))
        self._buf = None

    def forward(self, x):
        out = torch.transpose(x, self.dim0, self.dim1)
        self._buf = torch.empty_like(out)
        BH, BW, B = out.shape
        H = self.multiply_tensor.shape[1]
        W = self.multiply_tensor.shape[2]
        T = 1024
        grid0 = (H * W) // T
        _transpose_mul(grid=(grid0, 1, 1))(
            x, self.multiply_tensor, self._buf,
            B, BH, BW, H, W, T,
            D0=self.dim0, D1=self.dim1,
            BHc=BH, BWc=BW, Tc=T)
        return self._buf
