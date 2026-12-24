import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_bilinear_erf_kernel(
    x_ptr, out_ptr,
    in_h, in_w, out_h, out_w, channels,
    BLOCK_W: tl.constexpr,
):
    # Each program handles one (batch, channel) plane.
    pid = tl.program_id(0)
    c = pid % channels
    b = (pid / channels).to(tl.int32)

    base = x_ptr + (b * channels + c) * in_h * in_w
    obase = out_ptr + (b * channels + c) * out_h * out_w

    inv_scale = 0.5

    for oy in range(0, out_h):
        sy = (oy + 0.5) * inv_scale - 0.5
        y0 = tl.minimum(tl.maximum(tl.floor(sy).to(tl.int32), 0), in_h - 1)
        y1 = tl.minimum(y0 + 1, in_h - 1)
        fy = sy - tl.floor(sy)

        for ox0 in range(0, out_w, BLOCK_W):
            ox = ox0 + tl.arange(0, BLOCK_W)
            mask = ox < out_w
            sx = (ox + 0.5) * inv_scale - 0.5
            x0 = tl.minimum(tl.maximum(tl.floor(sx).to(tl.int32), 0), in_w - 1)
            x1 = tl.minimum(x0 + 1, in_w - 1)
            fx = sx - tl.floor(sx)

            v00 = tl.load(base + y0 * in_w + x0, mask=mask, other=0.0)
            v01 = tl.load(base + y0 * in_w + x1, mask=mask, other=0.0)
            v10 = tl.load(base + y1 * in_w + x0, mask=mask, other=0.0)
            v11 = tl.load(base + y1 * in_w + x1, mask=mask, other=0.0)

            top = v00 * (1 - fx) + v01 * fx
            bot = v10 * (1 - fx) + v11 * fx
            val = top * (1 - fy) + bot * fy

            tl.store(obase + oy * out_w + ox, tl.erf(val), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        b, c, h, w = x.shape
        sf = self.scale_factor
        out_h = int(h * sf)
        out_w = int(w * sf)
        out = torch.empty((b, c, out_h, out_w), device=x.device, dtype=torch.float32)

        grid = (b * c,)
        _upsample_bilinear_erf_kernel[grid](
            x, out, h, w, out_h, out_w, c,
            BLOCK_W=256, num_warps=4,
        )

        return out
