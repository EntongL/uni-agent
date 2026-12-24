import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_cos_kernel(x_ptr, out_ptr,
                         batch_size, in_channels, H_in, W_in, H_out, W_out):
    # Each program handles one (batch, channel, output_row) and loops over output cols
    b = tl.program_id(0)
    c = tl.program_id(1)
    oh = tl.program_id(2)

    # bilinear coordinate mapping used by torch F.interpolate
    # src = (dst + 0.5) * (in_size / out_size) - 0.5
    scale_h = H_in / H_out
    scale_w = W_in / W_out

    y_coord = (oh + 0.5) * scale_h - 0.5
    y0 = tl.floor(y_coord).to(tl.int32)
    fy = y_coord - y0
    y0_clamp = tl.maximum(tl.minimum(y0, H_in - 1), 0)
    y1_clamp = tl.maximum(tl.minimum(y0 + 1, H_in - 1), 0)

    base_row0 = ((b * in_channels + c) * H_in + y0_clamp) * W_in
    base_row1 = ((b * in_channels + c) * H_in + y1_clamp) * W_in

    for ow_start in range(0, W_out, BLOCK_W):
        ow = ow_start + tl.arange(0, BLOCK_W)
        mask = ow < W_out
        x_coord = (ow + 0.5) * scale_w - 0.5
        x0 = tl.floor(x_coord).to(tl.int32)
        fx = x_coord - x0
        x0_clamp = tl.maximum(tl.minimum(x0, W_in - 1), 0)
        x1_clamp = tl.maximum(tl.minimum(x0 + 1, W_in - 1), 0)

        top_left = tl.load(x_ptr + base_row0 + x0_clamp, mask=mask)
        top_right = tl.load(x_ptr + base_row0 + x1_clamp, mask=mask)
        bot_left = tl.load(x_ptr + base_row1 + x0_clamp, mask=mask)
        bot_right = tl.load(x_ptr + base_row1 + x1_clamp, mask=mask)

        top = top_left * (1 - fx) + top_right * fx
        bot = bot_left * (1 - fx) + bot_right * fx
        val = top * (1 - fy) + bot * fy
        val = tl.cos(val)

        out_off = ((b * in_channels + c) * H_out + oh) * W_out + ow
        tl.store(out_ptr + out_off, val, mask=mask)


BLOCK_W = 32


class ModelNew(nn.Module):
    def __init__(self, in_channels, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode
        self.in_channels = in_channels

    def forward(self, x):
        batch_size, in_channels, H_in, W_in = x.shape
        sf = self.scale_factor
        H_out = int(H_in * sf)
        W_out = int(W_in * sf)
        out = torch.empty((batch_size, in_channels, H_out, W_out), device=x.device, dtype=x.dtype)
        grid = (batch_size, in_channels, H_out)
        _bilinear_cos_kernel[grid](x, out, batch_size, in_channels, H_in, W_in, H_out, W_out,
                                   BLOCK_W=BLOCK_W)
        return out
