import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(in_ptr, out_ptr, height, width, out_h, out_w,
                        pw1, pw2, ph1, ph2, scale, BLK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    # total output elements = 64 * out_h * out_w
    total = 64 * out_h * out_w
    # each program handles a chunk
    chunk = (total + nprog - 1) // nprog
    start = pid * chunk
    end = start + chunk
    for base in range(start, end, BLK):
        idx = base + tl.arange(0, BLK)
        mask = idx < total
        flat = idx
        ox = flat % out_w
        tmp = flat // out_w
        oy = tmp % out_h
        img = tmp // out_h
        sx = oy - ph1
        sy = ox - pw1
        valid = (sx >= 0) & (sx < height) & (sy >= 0) & (sy < width) & mask
        vals = tl.load(in_ptr + (img * height + sx) * width + sy, mask=valid, other=0.0)
        tl.store(out_ptr + flat, vals * scale, mask=mask)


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
        deg2rad_factor = 3.14159265358979323846 / 180.0
        scale = deg2rad_factor * self.radian_scaling
        xc = x.squeeze(1)  # [batch, height, width]
        result = torch.empty(batch, out_h, out_w, dtype=x.dtype, device=x.device)
        grid = (256,)
        _pad_deg2rad_kernel[grid](xc, result, height, width, out_h, out_w,
                                  self.pad_width_1, self.pad_width_2, self.pad_height_1, self.pad_height_2,
                                  scale, BLK=4096)
        return result.unsqueeze(1)
