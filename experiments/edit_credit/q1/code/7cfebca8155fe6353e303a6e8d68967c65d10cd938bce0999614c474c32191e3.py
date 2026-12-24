import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(
    X, OUT,
    B, C, H, W,
    pad_w1, pad_w2, pad_h1, pad_h2,
    radian_scaling,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    out_h = H + pad_h1 + pad_h2
    out_w = W + pad_w1 + pad_w2
    total = B * C * out_h * out_w

    mask = offs < total
    offs = tl.where(mask, offs, 0)

    # decode output linear index -> (b, c, oh, ow)
    r = offs % out_w
    t = (offs // out_w) % out_h
    cc = (offs // (out_w * out_h)) % C
    b = offs // (out_w * out_h * C)

    # output spatial index -> input spatial index (pad region -> -1)
    iw = r - pad_w1
    ih = t - pad_h1
    in_mask = mask & (iw >= 0) & (iw < W) & (ih >= 0) & (ih < H)

    # gather from input linear layout (b, c, h, w)
    in_lin = (((b * C + cc) * H + ih) * W + iw)
    in_lin = tl.where(in_mask, in_lin, 0)
    x = tl.load(X + in_lin, mask=in_mask, other=0.0)

    # deg2rad then radian scaling
    y = x * (0.017453292519943295769236907684886127134428718885417) * radian_scaling
    y = tl.where(in_mask, y, 0.0)

    tl.store(OUT + offs, y, mask=mask)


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
        out_h = H + self.pad_height_1 + self.pad_height_2
        out_w = W + self.pad_width_1 + self.pad_width_2
        out = torch.empty((B, C, out_h, out_w), device=x.device, dtype=x.dtype)

        total = B * C * out_h * out_w
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        _pad_deg2rad_kernel[grid](
            x, out,
            B, C, H, W,
            self.pad_width_1, self.pad_width_2, self.pad_height_1, self.pad_height_2,
            self.radian_scaling,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
