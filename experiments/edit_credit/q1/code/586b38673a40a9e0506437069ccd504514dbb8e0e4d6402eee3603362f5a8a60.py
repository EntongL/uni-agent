import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(X, OUT,
                     N, C, H, W, OH, OW,
                     pt, pb, pl, pr,
                     plane_elems,
                     BLOCK_SIZE: tl.constexpr):
    # Each program handles one (n, c) output plane.  Within the plane, elementwise
    # 1D over the padded rows: local index -> (oh, ow) via div/mod (OW-major, NCHW
    # contiguous).  No 2D tile, no cross-program tile loop.
    nc = tl.program_id(0)
    n = nc // C
    c = nc % C

    src_base = (n * C + c) * (H * W)
    out_base = (n * C + c) * (OH * OW)

    e = tl.arange(0, BLOCK_SIZE)
    m = e < plane_elems

    ow = e % OW
    orow = e // OW
    sw = ow - pl
    sh = orow - pt
    valid = (sw >= 0) & (sw < W) & (sh >= 0) & (sh < H) & m

    xoff = src_base + sh * W + sw
    xoff = tl.where(valid, xoff, 0)
    x = tl.load(X + xoff, mask=valid)
    y = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    y = tl.where(valid, y, 0.0)
    tl.store(OUT + out_base + e, y, mask=m)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        # value = (pad_left, pad_right, pad_top, pad_bottom)  (last-first order)
        pl, pr, pt, pb = value
        self.pl = pl
        self.pr = pr
        self.pt = pt
        self.pb = pb

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        OH = H + self.pt + self.pb
        OW = W + self.pl + self.pr
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
        plane = OH * OW

        # BLOCK_SIZE = power of two >= plane_elems; grid = N*C (coreDim-safe)
        ROWS = triton.next_power_of_2(OH)
        WROW = triton.next_power_of_2(OW)
        BLOCK = ROWS * WROW

        _pad_sign_kernel[(N * C,)](
            x, out,
            N, C, H, W, OH, OW,
            self.pt, self.pb, self.pl, self.pr,
            plane,
            BLOCK_SIZE=BLOCK,
        )
        return out
