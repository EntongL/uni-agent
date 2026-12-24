import torch
import torch.nn as nn
import triton
import triton.language as tl


C = 0.000174532925  # deg2rad(rad_scale) = (pi/180)*rad_scale ~ x*s/100; also = 0.0174532925/100


@triton.jit
def _pad_deg2rad_kernel(
    X, Out, N, H, W, OH, OW, pw1, pw2, ph1, ph2, radian_scaling, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    base = row * OW
    h = row % OH
    oh = h - ph1
    oh = tl.where(oh < 0, -oh, oh)
    oh = tl.where(oh >= H, 2 * H - 2 - oh, oh)
    n = row // OH
    src_base = n * (H * W) + oh * W
    out_ptr = Out + base
    x_ptr = X + src_base
    for c0 in tl.range(0, OW, BLOCK):
        cols = c0 + tl.arange(0, BLOCK)
        mask = cols < OW
        w = tl.where(mask, cols, 0) - pw1
        w = tl.where(w < 0, -w, w)
        w = tl.where(w >= W, 2 * W - 2 - w, w)
        val = tl.load(x_ptr + w, mask=mask)
        tl.store(out_ptr + cols, val * radian_scaling, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        N, Cc, H, W = x.shape
        pw1, pw2 = self.pad_width_1, self.pad_width_2
        ph1, ph2 = self.pad_height_1, self.pad_height_2
        OH = H + ph1 + ph2
        OW = W + pw1 + pw2
        x = x.contiguous()
        out = torch.empty((N, 1, OH, OW), dtype=x.dtype, device=x.device)
        _pad_deg2rad_kernel[(N * OH,)](
            x, out, N, H, W, OH, OW, pw1, pw2, ph1, ph2,
            self.radian_scaling * C, BLOCK=128,
        )
        return out
