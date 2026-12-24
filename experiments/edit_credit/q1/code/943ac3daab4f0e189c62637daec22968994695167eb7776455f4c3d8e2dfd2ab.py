import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_cos_kernel(x, out,
                         batch_size, in_channels, in_h, in_w,
                         out_h, out_w,
                         scale_h, scale_w,
                         BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # Each program handles one (batch, channel) and a tile of output spatial dims
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    h_start = pid_h * BLOCK_H
    w_start = pid_w * BLOCK_W

    h_offsets = h_start + tl.arange(0, BLOCK_H)
    w_offsets = w_start + tl.arange(0, BLOCK_W)

    # Map output coords to input coords (align_corners=False, like F.interpolate default)
    # y_in = (y_out + 0.5) / scale - 0.5
    y_in = (h_offsets + 0.5) / scale_h - 0.5
    x_in = (w_offsets + 0.5) / scale_w - 0.5

    y0 = tl.floor(y_in).to(tl.int32)
    x0 = tl.floor(x_in).to(tl.int32)
    y1 = y0 + 1
    x1 = x0 + 1

    # Clamp to valid range
    y0_c = tl.maximum(tl.minimum(y0, in_h - 1), 0)
    y1_c = tl.maximum(tl.minimum(y1, in_h - 1), 0)
    x0_c = tl.maximum(tl.minimum(x0, in_w - 1), 0)
    x1_c = tl.maximum(tl.minimum(x1, in_w - 1), 0)

    wy = y_in - y0  # weight for y1
    wx = x_in - x0  # weight for x1
    wy = tl.maximum(tl.minimum(wy, 1.0), 0.0)
    wx = tl.maximum(tl.minimum(wx, 1.0), 0.0)

    base = x + (pid_b * in_channels + pid_c) * in_h * in_w

    # Load 4 corner values
    x00 = tl.load(base + y0_c[:, None] * in_w + x0_c[None, :])
    x01 = tl.load(base + y0_c[:, None] * in_w + x1_c[None, :])
    x10 = tl.load(base + y1_c[:, None] * in_w + x0_c[None, :])
    x11 = tl.load(base + y1_c[:, None] * in_w + x1_c[None, :])

    # Bilinear interpolation
    top = x00 * (1 - wx[None, :]) + x01 * wx[None, :]
    bot = x10 * (1 - wx[None, :]) + x11 * wx[None, :]
    val = top * (1 - wy[:, None]) + bot * wy[:, None]

    val = tl.cos(val)

    out_base = out + (pid_b * in_channels + pid_c) * out_h * out_w
    tl.store(out_base + h_offsets[:, None] * out_w + w_offsets[None, :], val)


class ModelNew(nn.Module):
    def __init__(self, in_channels, scale_factor, mode):
        super().__init__()
        self.in_channels = in_channels
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        batch_size, in_channels, in_h, in_w = x.shape
        scale = self.scale_factor
        out_h = int(in_h * scale)
        out_w = int(in_w * scale)
        out = torch.empty((batch_size, in_channels, out_h, out_w), device=x.device, dtype=x.dtype)

        BLOCK_H = 8
        BLOCK_W = 8
        grid = (batch_size, in_channels, triton.cdiv(out_h, BLOCK_H), triton.cdiv(out_w, BLOCK_W))
        _bilinear_cos_kernel[grid](x, out,
                                   batch_size, in_channels, in_h, in_w,
                                   out_h, out_w,
                                   scale, scale,
                                   BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
