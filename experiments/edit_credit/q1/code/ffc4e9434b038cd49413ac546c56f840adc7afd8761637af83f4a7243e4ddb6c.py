import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(x_ptr, y_ptr,
                        in_h, in_w, out_h, out_w,
                        pw1, ph1, pw2, ph2, rad_scale,
                        BLOCK_SIZE: tl.constexpr):
    # one program handles one (b,c) plane; loops over all output pixels
    pid = tl.program_id(0)
    base_x = pid * in_h * in_w
    base_y = pid * out_h * out_w
    total = out_h * out_w
    for start in tl.range(0, total, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        oh = offs // out_w
        ow = offs % out_w
        ih = oh - ph1
        iw = ow - pw1
        valid = mask & (ih >= 0) & (ih < in_h) & (iw >= 0) & (iw < in_w)
        in_off = base_x + ih * in_w + iw
        val = tl.load(x_ptr + in_off, mask=valid, other=0.0)
        val = (val * 0.017453292519943295) * rad_scale
        tl.store(y_ptr + base_y + offs, val, mask=mask)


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
        pw1, ph1, pw2, ph2 = self.pad_width_1, self.pad_height_1, self.pad_width_2, self.pad_height_2
        out_h = H + ph1 + ph2
        out_w = W + pw1 + pw2
        x = x.contiguous()
        y = torch.zeros(B, C, out_h, out_w, device=x.device, dtype=x.dtype)
        grid = (B * C,)
        _pad_deg2rad_kernel[grid](x, y,
                                  H, W, out_h, out_w,
                                  pw1, ph1, pw2, ph2, self.radian_scaling,
                                  BLOCK_SIZE=256)
        return y
