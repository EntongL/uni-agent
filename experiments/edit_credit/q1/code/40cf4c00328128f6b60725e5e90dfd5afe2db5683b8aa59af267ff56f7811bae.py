import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(X, OUT,
                     N, C, H, W, OH, OW,
                     pt, pb, pl, pr,
                     WROW,
                     ROWS_PER_PROG: tl.constexpr):
    pid = tl.program_id(0)  # linear over N*C
    nc = pid
    n = nc // C
    c = nc % C

    # source row base: each (n,c) plane is H*W contiguous
    src_base = (n * C + c) * (H * W)
    out_base = (n * C + c) * (OH * OW)

    r0 = tl.arange(0, ROWS_PER_PROG)
    col = tl.arange(0, WROW)

    for rb in tl.range(0, OH, ROWS_PER_PROG):
        orow = rb + r0
        orow_ok = orow < OH
        # source row = out_row - pt, valid inside source rows
        srow = orow - pt
        srow_ok = (srow >= 0) & (srow < H) & orow_ok
        # column tile: ow = col, sw = col - pl, valid inside source cols
        sw = col - pl
        scol_ok = (sw >= 0) & (sw < W)

        src_ok = srow_ok[:, None] & scol_ok[None, :]
        xoff = src_base + srow[:, None] * W + sw[None, :]
        xoff = tl.where(src_ok, xoff, 0)
        x = tl.load(X + xoff, mask=src_ok)
        y = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
        y = tl.where(src_ok, y, 0.0)

        ooff = out_base + orow[:, None] * OW + col[None, :]
        omask = orow_ok[:, None] & (col < OW)[None, :]
        tl.store(OUT + ooff, y, mask=omask)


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

        # static tile dims (all powers of two), no while-loop, no scalar trip counts
        WROW = triton.next_power_of_2(OW)
        rows_per_prog = 1
        while rows_per_prog < 16 and (rows_per_prog * WROW) <= 1024:
            rows_per_prog *= 2

        grid = (N * C,)
        _pad_sign_kernel[grid](
            x, out,
            N, C, H, W, OH, OW,
            self.pt, self.pb, self.pl, self.pr,
            WROW,
            ROWS_PER_PROG=rows_per_prog,
        )
        return out
