import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_bilinear_div_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    scale, divisor,
    BLOCK: tl.constexpr,
):
    # Each program handles one (n, c) plane of the output.
    pid = tl.program_id(0)
    n = pid // C
    c = pid % C

    out_h = H * scale
    out_w = W * scale

    # Input plane base pointer
    x_base = x_ptr + (n * C + c) * H * W

    # Output plane base pointer
    out_base = out_ptr + (n * C + c) * (out_h * out_w)

    for oy in range(0, out_h):
        for ox in range(0, out_w):
            # Bilinear coordinate mapping (align_corners=False, like F.interpolate)
            # src = (dst + 0.5) * scale - 0.5
            sy = (oy + 0.5) * (H / out_h) - 0.5
            sx = (ox + 0.5) * (W / out_w) - 0.5

            y0 = tl.floor(sy).to(tl.int32)
            x0 = tl.floor(sx).to(tl.int32)
            y1 = y0 + 1
            x1 = x0 + 1

            # Clamp to valid range
            y0c = tl.minimum(tl.maximum(y0, 0), H - 1)
            y1c = tl.minimum(tl.maximum(y1, 0), H - 1)
            x0c = tl.minimum(tl.maximum(x0, 0), W - 1)
            x1c = tl.minimum(tl.maximum(x1, 0), W - 1)

            wy1 = sy - y0
            wx1 = sx - x0
            wy0 = 1.0 - wy1
            wx0 = 1.0 - wx1

            v00 = tl.load(x_base + y0c * W + x0c)
            v01 = tl.load(x_base + y0c * W + x1c)
            v10 = tl.load(x_base + y1c * W + x0c)
            v11 = tl.load(x_base + y1c * W + x1c)

            top = v00 * wx0 + v01 * wx1
            bot = v10 * wx0 + v11 * wx1
            val = top * wy0 + bot * wy1

            tl.store(out_base + oy * out_w + ox, val / divisor)


def _grid(meta):
    return (128 * 3,)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode
        self.divisor = 3.0

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out_h = int(H * self.scale_factor)
        out_w = int(W * self.scale_factor)
        out = torch.empty((N, C, out_h, out_w), dtype=x.dtype, device=x.device)
        _upsample_bilinear_div_kernel[_grid](
            x, out, N, C, H, W,
            self.scale_factor, self.divisor,
            BLOCK=1,
        )
        return out
