import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(
    x_ptr,
    out_ptr,
    B, C, H, W,
    out_h, out_w,
    pw1, ph1,
    scaling,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * C * out_h * out_w
    mask = offs < total

    # decode flat output index -> (b, c, oh, ow)
    ow = offs % out_w
    tmp = offs // out_w
    oh = tmp % out_h
    tmp = tmp // out_h
    c = tmp % C
    b = tmp // C

    iw = ow - pw1
    ih = oh - ph1
    inside = (iw >= 0) & (iw < W) & (ih >= 0) & (ih < H)

    xoff = ((b * C + c) * H + ih) * W + iw
    xoff = tl.where(mask & inside, xoff, 0)

    val = tl.load(x_ptr + xoff, mask=mask & inside, other=0.0)
    res = val * scaling
    tl.store(out_ptr + offs, res, mask=mask)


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
        pw1, pw2 = self.pad_width_1, self.pad_width_2
        ph1, ph2 = self.pad_height_1, self.pad_height_2
        out_h = H + ph1 + ph2
        out_w = W + pw1 + pw2
        out = torch.empty((B, C, out_h, out_w), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 256
        total = B * C * out_h * out_w
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_deg2rad_kernel[grid](
            x, out, B, C, H, W, out_h, out_w, pw1, ph1,
            self.radian_scaling,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
