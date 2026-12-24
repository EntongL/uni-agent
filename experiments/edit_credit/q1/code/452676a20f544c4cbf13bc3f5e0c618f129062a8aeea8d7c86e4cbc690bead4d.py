import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_pad2d_kernel(X, OUT,
                        H, W,
                        PT, PB,
                        MINV, MAXV, PADV,
                        ROWS_PER_PROG: tl.constexpr,
                        BW: tl.constexpr,
                        BH: tl.constexpr):
    pid = tl.program_id(0)

    r0 = pid * ROWS_PER_PROG
    roff = r0 + tl.arange(0, BH)

    Wt = W + 2

    col = tl.arange(0, BW)

    # source (b,c) in-image position for each output (roff, col)
    vcol = tl.where(col >= 1, col - 1, 0)
    vrow = tl.where(roff >= PT, roff - PT, 0)
    x_idx = r0 + vrow[:, None] * W + vcol[None, :]
    valid_in = (roff >= PT) & (roff < (H + PT)) & (col >= 1) & (col <= W)
    x2d = tl.load(X + x_idx, mask=valid_in[:, None], other=PADV)
    x2d = tl.maximum(x2d, MINV)
    x2d = tl.minimum(x2d, MAXV)

    is_pad = ((col[None, :] == 0) | (col[None, :] == W) |
              (roff[:, None] == PT) | (roff[:, None] == (H + PT)))
    val = tl.where(is_pad, PADV, x2d)

    rmask = roff < (H + 2)
    out_mask = (col[None, :] < Wt) & rmask[:, None]
    obase = pid * (ROWS_PER_PROG * Wt) + roff[:, None] * Wt + col[None, :]
    tl.store(OUT + obase, val, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, min_val, max_val, pad_size, padding_value):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.pad_size = pad_size
        self.padding_value = padding_value

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        pt, pl, pb, pr = self.pad_size
        OH = H + pt + pb
        OW = W + pl + pr
        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)
        total_rows = B * C * OH
        if total_rows > 0:
            ROWS_PER_PROG = 2
            nprog = (total_rows + ROWS_PER_PROG - 1) // ROWS_PER_PROG
            _clamp_pad2d_kernel[(nprog,)](
                x, out, H, W, pt, pb,
                self.min_val, self.max_val, self.padding_value,
                ROWS_PER_PROG=ROWS_PER_PROG,
                BW=OW, BH=ROWS_PER_PROG,
            )
        return out
