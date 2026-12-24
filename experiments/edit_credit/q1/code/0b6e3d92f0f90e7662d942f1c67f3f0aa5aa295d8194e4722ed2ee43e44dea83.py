import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_sigmoid_kernel(X, OUT,
                         N, C, H, W,
                         shift_c, shift_h,
                         HW, CHW,
                         RPP: tl.constexpr,
                         BW: tl.constexpr):
    pid = tl.program_id(0)
    row_start = pid * RPP
    w_arange = tl.arange(0, BW)

    for ri in tl.static_range(RPP):
        row_id = row_start + ri

        h = row_id % H
        tmp = row_id // H
        c = tmp % C
        n = tmp // C

        # Safe positive modular arithmetic for circular roll
        in_c = (c - shift_c + C) % C
        in_h = (h - shift_h + H) % H

        out_base = n * CHW + c * HW + h * W
        in_base = n * CHW + in_c * HW + in_h * W

        vals = tl.load(X + in_base + w_arange)
        vals = tl.sigmoid(vals)
        tl.store(OUT + out_base + w_arange, vals)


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
        total_rows = N * C * H

        # We process W elements at a time (one full row of W)
        # Each program handles RPP rows
        # grid = total_rows / RPP must be <= 65535
        RPP = 1
        while total_rows // RPP > 65535:
            RPP *= 2

        BW = W  # process full W dimension at once (W=256)
        grid_size = total_rows // RPP
        grid = (grid_size,)
        _roll_sigmoid_kernel[grid](
            x_contig, out,
            N, C, H, W,
            shift_c, shift_h,
            HW, CHW,
            RPP=RPP,
            BW=BW,
        )
        return out
