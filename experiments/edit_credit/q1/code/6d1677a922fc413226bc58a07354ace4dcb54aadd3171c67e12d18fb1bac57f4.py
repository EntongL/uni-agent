import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(
    x_ptr, y_ptr,
    B, H, W,
    ph1, ph2, pw1, pw2,
    scale,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)

    n = row // (H + ph1 + ph2)
    h = row % (H + ph1 + ph2)
    src_h = h - ph1

    offs = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    w_max = W + pw1 + pw2
    in_w = offs < w_max
    src_w = offs - pw1

    in_h = (src_h >= 0) & (src_h < H)
    in_src = in_w & in_h & (src_w >= 0) & (src_w < W)

    # x layout: [B, 1, H, W]
    x_off = ((n * H + src_h) * W + src_w).to(tl.int64)
    val = tl.load(x_ptr + x_off, mask=in_src, other=0.0)
    val = val * (0.017453292380955629) * scale
    val = tl.where(in_src, val, 0.0)

    y_off = ((n * (H + ph1 + ph2) + h) * w_max + offs).to(tl.int64)
    tl.store(y_ptr + y_off, val, mask=in_w)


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
        y = torch.empty((B, C, H_out, W_out), device=x.device, dtype=x.dtype)
        yv = y.view(B, H_out, W_out)

        BLOCK_SIZE = 256
        nw = triton.cdiv(W_out, BLOCK_SIZE)
        grid = (B * H_out, nw)
        _pad_deg2rad_kernel[grid](
            x, yv,
            B, H, W,
            self.pad_height_1, self.pad_height_2, self.pad_width_1, self.pad_width_2,
            self.radian_scaling,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
