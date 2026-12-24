import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_gelu_kernel(x_ptr, out_ptr, channels, height, width,
                          out_height, out_width, scale,
                          BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    plane = pid
    batch = plane // channels
    channel = plane % channels

    in_base = x_ptr + (batch * channels + channel) * height * width
    out_base = out_ptr + (batch * channels + channel) * out_height * out_width

    for oy0 in range(0, out_height, BLOCK):
        for ox0 in range(0, out_width, BLOCK):
            oy = oy0 + tl.arange(0, BLOCK)
            ox = ox0 + tl.arange(0, BLOCK)
            in_y = (oy + 0.5) / scale - 0.5
            in_x = (ox + 0.5) / scale - 0.5
            in_y = tl.minimum(tl.maximum(in_y, 0.0), tl.float32(height - 1))
            in_x = tl.minimum(tl.maximum(in_x, 0.0), tl.float32(width - 1))
            y0 = tl.floor(in_y).to(tl.int32)
            x0 = tl.floor(in_x).to(tl.int32)
            y1 = tl.minimum(y0 + 1, height - 1)
            x1 = tl.minimum(x0 + 1, width - 1)
            fy = in_y - y0.to(tl.float32)
            fx = in_x - x0.to(tl.float32)

            v00 = tl.load(in_base + y0 * width + x0)
            v01 = tl.load(in_base + y0 * width + x1)
            v10 = tl.load(in_base + y1 * width + x0)
            v11 = tl.load(in_base + y1 * width + x1)

            top = v00 * (1 - fx) + v01 * fx
            bot = v10 * (1 - fx) + v11 * fx
            val = top * (1 - fy) + bot * fy

            sqrt_2_over_pi = 0.7978845608028654
            cubic = 0.044715
            inner = sqrt_2_over_pi * (val + cubic * val * val * val)
            exp_2z = tl.exp(2.0 * inner)
            tanh_val = (exp_2z - 1.0) / (exp_2z + 1.0)
            gelu_val = 0.5 * val * (1.0 + tanh_val)

            tl.store(out_base + oy * out_width + ox, gelu_val)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        batch, channels, height, width = x.shape
        scale = self.scale_factor
        out_height = int(height * scale)
        out_width = int(width * scale)
        out = torch.empty((batch, channels, out_height, out_width),
                          device=x.device, dtype=x.dtype)
        BLOCK = 8
        grid = (batch * channels,)
        _bilinear_gelu_kernel[(grid,)](
            x, out, channels, height, width, out_height, out_width, scale,
            BLOCK=BLOCK,
        )
        return out
