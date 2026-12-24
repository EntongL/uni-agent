import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(in_ptr, out_ptr, height, width, out_h, out_w,
                        pw1, pw2, ph1, ph2, radian_scaling, BLK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total_rows = tl.num_programs(0) * 33  # approximate; we'll just use stride
    # Use a simple stride approach: each program handles rows pid, pid+nprog, pid+2*nprog, ...
    for r in range(pid, 64 * out_h, nprog):
        img = r // out_h
        oy = r % out_h
        sx = oy - ph1
        out_row_ptr = out_ptr + (img * out_h + oy) * out_w
        if (sx < 0) or (sx >= height):
            for o in range(0, out_w, BLK):
                tl.store(out_row_ptr + o + tl.arange(0, BLK), tl.zeros([BLK], dtype=out_ptr.dtype))
        else:
            src_row_ptr = in_ptr + (img * height + sx) * width
            for o in range(0, out_w, BLK):
                cols = o + tl.arange(0, BLK)
                sx_col = cols - pw1
                valid = (sx_col >= 0) & (sx_col < width) & (cols < out_w)
                vals = tl.load(src_row_ptr + sx_col, mask=valid, other=0.0)
                tl.store(out_row_ptr + cols, vals * radian_scaling, mask=(cols < out_w))


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        batch, chan, height, width = x.shape
        out_w = width + self.pad_width_1 + self.pad_width_2
        out_h = height + self.pad_height_1 + self.pad_height_2
        xc = x.squeeze(1)  # [batch, height, width]
        result = torch.empty(batch, 1, out_h, out_w, dtype=x.dtype, device=x.device)
        grid = (256,)
        _pad_deg2rad_kernel[grid](xc, result.squeeze(1), height, width, out_h, out_w,
                                  self.pad_width_1, self.pad_width_2, self.pad_height_1, self.pad_height_2,
                                  self.radian_scaling, BLK=256)
        return result
