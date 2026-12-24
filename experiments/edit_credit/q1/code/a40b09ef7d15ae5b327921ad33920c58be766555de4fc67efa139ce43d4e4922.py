import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_bilinear_upsample_kernel(
    x_ptr, out_ptr,
    threshold,
    in_h, in_w, out_h, out_w,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, channel) plane.
    b = tl.program_id(0)
    c = tl.program_id(1)

    # Input plane base: x[b, c, :, :]
    x_base = x_ptr + (b * in_h + 0) * in_w + c * 0  # channel stride handled below
    # Actually layout is [batch, channel, h, w]; stride for channel = in_h*in_w
    plane_in = x_ptr + (b * in_h * in_w) + (c * in_h * in_w)
    plane_out = out_ptr + (b * out_h * out_w) + (c * out_h * out_w)

    for oy in range(0, out_h, BLOCK):
        for ox in range(0, out_w, BLOCK):
            oyv = oy + tl.arange(0, BLOCK)
            oxv = ox + tl.arange(0, BLOCK)
            mask = (oyv < out_h) & (oxv < out_w)

            # Bilinear upsample with scale_factor=2:
            # out coordinate maps to input coordinate: in = (out + 0.5) * (in/out) - 0.5
            # For scale 2: in = out / 2
            # PyTorch bilinear: input_coord = (output_coord + 0.5) * (in_size / out_size) - 0.5
            in_y = (oyv + 0.5) * (in_h / out_h) - 0.5
            in_x = (oxv + 0.5) * (in_w / out_w) - 0.5

            y0 = tl.floor(in_y).to(tl.int32)
            x0 = tl.floor(in_x).to(tl.int32)
            y1 = y0 + 1
            x1 = x0 + 1

            wy = in_y - y0
            wx = in_x - x0

            y0c = tl.minimum(tl.maximum(y0, 0), in_h - 1)
            y1c = tl.minimum(tl.maximum(y1, 0), in_h - 1)
            x0c = tl.minimum(tl.maximum(x0, 0), in_w - 1)
            x1c = tl.minimum(tl.maximum(x1, 0), in_w - 1)

            v00 = tl.load(plane_in + y0c * in_w + x0c, mask=mask, other=0.0)
            v01 = tl.load(plane_in + y0c * in_w + x1c, mask=mask, other=0.0)
            v10 = tl.load(plane_in + y1c * in_w + x0c, mask=mask, other=0.0)
            v11 = tl.load(plane_in + y1c * in_w + x1c, mask=mask, other=0.0)

            # Apply threshold (ge) to input values, then bilinear interpolate
            v00 = tl.where(v00 >= threshold, 1.0, 0.0)
            v01 = tl.where(v01 >= threshold, 1.0, 0.0)
            v10 = tl.where(v10 >= threshold, 1.0, 0.0)
            v11 = tl.where(v11 >= threshold, 1.0, 0.0)

            top = v00 * (1.0 - wx) + v01 * wx
            bot = v10 * (1.0 - wx) + v11 * wx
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
        out = torch.empty((batch, channels, out_h, out_w), dtype=torch.float32, device=x.device)

        BLOCK = 32
        grid = (batch, channels)
        _ge_bilinear_upsample_kernel[grid](
            x, out,
            self.threshold,
            in_h, in_w, out_h, out_w,
            BLOCK=BLOCK,
        )
        return out
