import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_sigmoid_2d(X, OUT,
                     N, C, H, W,
                     shift_c, shift_h,
                     HW, CHW,
                     BH: tl.constexpr, BW: tl.constexpr):
    # Grid: (N*C, cdiv(H*BH, BH) * cdiv(W, BW))
    # Actually let's use: grid = (N*C*tiles_h, tiles_w)
    # Simpler: grid axis 0 = n*C + c (NC values), axis 1 = h*w tile linearized
    # Let me use: each program handles a (BH x BW) tile at position (c, h_tile, w_tile) for all n
    # No, that's complex. Let me use flat 2D:
    # Axis 0: indexes into (N*C*H) rows, but tiled by BH
    # Axis 1: indexes into W, tiled by BW

    row_tile = tl.program_id(0)
    w_tile = tl.program_id(1)

    # Each row_tile handles BH consecutive rows
    row_start = row_tile * BH

    h_base = row_start  # we'll decompose each row

    w_offsets = w_tile * BW + tl.arange(0, BW)

    for hi in tl.range(BH):
        row_id = row_start + hi
        h = row_id % H
        tmp_rc = row_id // H
        c = tmp_rc % C
        n = tmp_rc // C

        in_c = (c - shift_c + C) % C
        in_h = (h - shift_h + H) % H

        out_base = n * CHW + c * HW + h * W
        in_base = n * CHW + in_c * HW + in_h * W

        vals = tl.load(X + in_base + w_offsets)
        res = tl.sigmoid(vals)
        tl.store(OUT + out_base + w_offsets, res)


class ModelNew(nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        N, C, H, W = x.shape
        shift_c, shift_h = self.shift_amount
        x_contig = x.contiguous()
        out = torch.empty_like(x_contig)
        HW = H * W
        CHW = C * HW

        BW = 64
        BH = 4
        tiles_w = W // BW  # 256//64 = 4
        total_rows = N * C * H  # 524288
        tiles_h = total_rows // BH  # 524288//4 = 131072

        # grid = (tiles_h, tiles_w) = (131072, 4) -> 131072 > 65535!
        # Need larger BH. BH=8 -> tiles_h=65536, still >65535
        # BH=16 -> tiles_h=32768, ok. grid=(32768, 4) total programs=131072 but each dim <65535

        BH = 16
        tiles_h = total_rows // BH  # 32768
        grid = (tiles_h, tiles_w)
        _roll_sigmoid_2d[grid](
            x_contig, out,
            N, C, H, W,
            shift_c, shift_h,
            HW, CHW,
            BH=BH, BW=BW,
        )
        return out
