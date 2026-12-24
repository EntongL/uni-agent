import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(x_ptr, out_ptr,
                        C, H, W,
                        ph1, pw1,
                        OH, OW,
                        DEG2RAD, RAD_SCALE,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    total = C * OH * OW
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    # linear index -> (c, oh, ow)
    rem = offs % (OH * OW)
    c = offs // (OH * OW)
    oh = rem // OW
    ow = rem % OW

    ih = oh - ph1
    iw = ow - pw1
    in_mask = mask & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)

    in_lin = ((c * H + ih) * W + iw)
    val = tl.load(x_ptr + in_lin, mask=in_mask, other=0.0)
    val = val * DEG2RAD * RAD_SCALE
    tl.store(out_ptr + offs, val, mask=mask)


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
        pw1 = self.pad_width_1
        ph1 = self.pad_height_1
        OW = W + pw1 + self.pad_width_2
        OH = H + ph1 + self.pad_height_2

        x = x.contiguous()
        x2d = x.view(B * C, H, W)
        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)
        out2d = out.view(B * C, OH, OW)

        C2 = B * C
        total = C2 * OH * OW
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        _pad_deg2rad_kernel[grid](
            x2d, out2d,
            C2, H, W,
            ph1, pw1,
            OH, OW,
            torch.pi / 180.0, self.radian_scaling,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
