import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_bilinear_upsample_kernel(
    x_ptr, out_ptr,
    in_h, in_w, out_h, out_w,
    C,
    threshold,
    scale,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    py = tl.program_id(0)
    px = tl.program_id(1)
    bc = tl.program_id(2)
    b = bc // C
    c = bc % C

    plane_in = x_ptr + (b * C + c) * in_h * in_w
    plane_out = out_ptr + (b * C + c) * out_h * out_w

    oyv = py * BLOCK_H + tl.arange(0, BLOCK_H)
    oxv = px * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = (oyv < out_h) & (oxv < out_w)

    in_y = (oyv.to(tl.float32) + 0.5) * scale - 0.5
    in_x = (oxv.to(tl.float32) + 0.5) * scale - 0.5

    y0 = tl.floor(in_y).to(tl.int32)
    x0 = tl.floor(in_x).to(tl.int32)
    y1 = y0 + 1
    x1 = x0 + 1

    wy = in_y - y0.to(tl.float32)
    wx = in_x - x0.to(tl.float32)

    y0c = tl.minimum(tl.maximum(y0, 0), in_h - 1)
    y1c = tl.minimum(tl.maximum(y1, 0), in_h - 1)
    x0c = tl.minimum(tl.maximum(x0, 0), in_w - 1)
    x1c = tl.minimum(tl.maximum(x1, 0), in_w - 1)

    v00 = tl.load(plane_in + y0c * in_w + x0c, mask=mask, other=0.0)
    v01 = tl.load(plane_in + y0c * in_w + x1c, mask=mask, other=0.0)
    v10 = tl.load(plane_in + y1c * in_w + x0c, mask=mask, other=0.0)
    v11 = tl.load(plane_in + y1c * in_w + x1c, mask=mask, other=0.0)

    g00 = tl.where(v00 >= threshold, 1.0, 0.0)
    g01 = tl.where(v01 >= threshold, 1.0, 0.0)
    g10 = tl.where(v10 >= threshold, 1.0, 0.0)
    g11 = tl.where(v11 >= threshold, 1.0, 0.0)

    top = g00 * (1.0 - wx) + g01 * wx
    bot = g10 * (1.0 - wx) + g11 * wx
    result = top * (1.0 - wy) + bot * wy

    tl.store(plane_out + oyv * out_w + oxv, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, threshold, scale_factor, mode):
        super().__init__()
        self.threshold = threshold
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        x = x.contiguous()
        batch, channels, in_h, in_w = x.shape
        out_h = in_h * self.scale_factor
        out_w = in_w * self.scale_factor
        scale = in_h / out_h
        out = torch.empty((batch, channels, out_h, out_w), dtype=torch.float32, device=x.device)

        BLOCK_H = 64
        BLOCK_W = 64
        grid = (out_h // BLOCK_H, out_w // BLOCK_W, batch * channels)
        _ge_bilinear_upsample_kernel[grid](
            x, out,
            in_h, in_w, out_h, out_w,
            channels,
            self.threshold,
            scale,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out
