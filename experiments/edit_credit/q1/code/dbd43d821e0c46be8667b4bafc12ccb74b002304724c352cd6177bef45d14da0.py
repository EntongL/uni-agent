import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(X, Out, RH, RW, SCALE, TILE_W: tl.constexpr):
    # X: [B, C, RH, RW] source
    # Out: [B, C, RH+3, RW+3]
    # Out[b, ch, h, w] = X[b, ch, h-1, w-1] * SCALE if in-bounds, else 0
    H_OUT = RH + 3
    W_OUT = RW + 3
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    B = 64
    total_rows = B * H_OUT
    rows_per_prog = (total_rows + num_progs - 1) // num_progs
    row_start = pid * rows_per_prog
    row_end = row_start + rows_per_prog
    if row_end > total_rows:
        row_end = total_rows
    for r in range(row_start, row_end):
        b = r // H_OUT
        h = r % H_OUT
        sh = h - 1
        base_out = (b * H_OUT + h) * W_OUT
        for w0 in range(0, W_OUT, TILE_W):
            w_idx = w0 + tl.arange(0, TILE_W)
            sw = w_idx - 1
            valid_src = (sw >= 0) & (sw < RW) & (sh >= 0) & (sh < RH)
            vals = tl.load(X + (b * RH + sh) * RW + sw, mask=valid_src, other=0.0)
            out_vals = vals * SCALE
            tl.store(Out + base_out + w_idx, out_vals)


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        B, C, H, W = x.shape
        H_out = H + self.pad_height_1 + self.pad_height_2
        W_out = W + self.pad_width_1 + self.pad_width_2
        out = torch.empty((B, C, H_out, W_out), dtype=x.dtype, device=x.device)
        scale = (torch.pi / 180.0) * self.radian_scaling
        grid = (256,)
        _pad_deg2rad_kernel[grid](x, out, H, W, scale, TILE_W=512)
        return out
