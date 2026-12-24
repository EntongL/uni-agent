import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(Xp, Out,
                        H, W, OH, OW,
                        pw1, ph1,
                        scaling,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < OH * OW

    ow = offs % OW
    oh = offs // OW
    in_h = oh - ph1
    in_w = ow - pw1

    inside = (in_h >= 0) & (in_h < H) & (in_w >= 0) & (in_w < W)
    in_off = in_h * W + in_w
    x = tl.load(Xp + in_off, mask=inside & mask, other=0.0)
    rad = x * 0.017453292519943295
    y = tl.where(inside, rad * scaling, 0.0)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        N, C, H, W = x.shape
        OH = H + self.pad_height_1 + self.pad_height_2
        OW = W + self.pad_width_1 + self.pad_width_2
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
        numel = out.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _pad_deg2rad_kernel[grid](
            x, out,
            H, W, OH, OW,
            self.pad_width_1, self.pad_height_1,
            self.radian_scaling,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
