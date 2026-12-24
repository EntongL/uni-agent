import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bi_lnot_kernel(
    inp, outp,
    B, C, H_IN, W_IN, H_OUT, W_OUT,
    COLS_PER_TILE, RPI,
):
    # grid = (B, C, W_OUT // COLS_PER_TILE)
    # One program handles one (b, c) and one COLS_PER_TILE-wide column block,
    # looping over all H_OUT rows in RPI-row tiles.
    b = tl.program_id(0)
    c = tl.program_id(1)
    c0 = tl.program_id(2) * COLS_PER_TILE

    # ---- constant per-program column geometry (valid for all rows) ----
    cw_all = tl.arange(0, COLS_PER_TILE) + c0          # actual out-col 0..OW-1
    # bilinear align_corners=False analytic source x:  xs = (c - 1) / W_IN
    # (since OW = 2*W_IN  =>  (c+0.5)/2 - 0.5 = (c-1)/2 = (c-1)/W_IN)
    xs_all = (cw_all - 1) / W_IN
    j_left = tl.floor(xs_all)
    j_right = j_left + 1.0
    wc_all = xs_all - j_left
    j0 = tl.where(j_left < 0, 0, tl.where(j_left >= W_IN, W_IN - 1, j_left)).to(tl.int32)
    j1 = tl.where(j_right < 0, 0, tl.where(j_right >= W_IN, W_IN - 1, j_right)).to(tl.int32)
    # zero the weight for the last tile's padded lanes (cw_all >= OW)
    wc_safe = wc_all * tl.where(cw_all < W_OUT, 1.0, 0.0)

    base_in = (b * C + c) * H_IN * W_IN
    base_out = (b * C + c) * H_OUT * W_OUT

    r_all = tl.arange(0, RPI)
    for r0 in range(0, H_OUT, RPI):
        r = r_all + r0
        r_valid = r < H_OUT
        # bilinear align_corners=False analytic source y:  ys = (r - 1) / H_IN
        ys = (r - 1) / H_IN
        i_top = tl.floor(ys)
        i_bot = i_top + 1.0
        wr = ys - i_top
        i0 = tl.where(i_top < 0, 0, tl.where(i_top >= H_IN, H_IN - 1, i_top)).to(tl.int32)
        i1 = tl.where(i_bot < 0, 0, tl.where(i_bot >= H_IN, H_IN - 1, i_bot)).to(tl.int32)

        # ---- broadcast shapes:  [RPI, COLS_PER_TILE] ----
        re = r[:, None]
        rv = r_valid[:, None]
        wr2 = wr[:, None]
        i0e = i0[:, None]
        i1e = i1[:, None]
        wc2 = wc_safe[None, :]
        j0e = j0[None, :]
        j1e = j1[None, :]

        v00 = tl.load(inp + base_in + i0e * W_IN + j0e, mask=rv, other=0.0)
        v01 = tl.load(inp + base_in + i0e * W_IN + j1e, mask=rv, other=0.0)
        v10 = tl.load(inp + base_in + i1e * W_IN + j0e, mask=rv, other=0.0)
        v11 = tl.load(inp + base_in + i1e * W_IN + j1e, mask=rv, other=0.0)

        val = ((1.0 - wr2) * (1.0 - wc2) * v00
               + (1.0 - wr2) * wc2 * v01
               + wr2 * (1.0 - wc2) * v10
               + wr2 * wc2 * v11)

        tl.store(outp + base_out + re * W_OUT + (c0 + tl.arange(0, COLS_PER_TILE))[None, :],
                 val, mask=rv)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode, align_corners):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x):
        dev = x.device
        B, C, H, W = x.shape
        sf = self.scale_factor
        if not isinstance(sf, (int, float)) or (isinstance(sf, float) and not sf.is_integer()):
            sf = float(sf)
        sf = int(round(float(sf)))
        OH = H * sf
        OW = W * sf

        if (self.mode == "bilinear" and self.align_corners is False
                and sf == 2 and x.dtype == torch.float32
                and B * C <= 128 and OW <= 4096 and OH <= 4096):
            inp = x.contiguous()
            out = torch.empty((B, C, OH, OW), device=dev, dtype=torch.float32)
            # canonical fixed grid: (B, C, OW // COLS_PER_TILE); loop rows with RPI.
            COLS_PER_TILE = triton.next_power_of_2(OW)
            while (OW % COLS_PER_TILE) != 0 and COLS_PER_TILE > 1:
                COLS_PER_TILE = COLS_PER_TILE // 2
            RPI = 32
            while (OH % RPI) != 0 and RPI > 1:
                RPI = RPI // 2
            grid = (B, C, OW // COLS_PER_TILE)
            _bi_lnot_kernel[grid](
                inp, out, B, C, H, W, OH, OW, COLS_PER_TILE, RPI,
            )
            return out

        # Fallback path for any non-canonical init: exact torch semantics.
        y = F.interpolate(x, scale_factor=self.scale_factor,
                          mode=self.mode, align_corners=self.align_corners)
        y = torch.logical_not(y)
        return y
