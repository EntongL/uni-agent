import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _interp_min_kernel(
    x_ptr, out_ptr,
    in_h, in_w, out_h, out_w,
    C,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, channel) plane.
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C

    # Input plane base: x[b, c, :, :]
    in_base = x_ptr + (b * C + c) * in_h * in_w
    # Output plane base: out[b, c, :, :]
    out_base = out_ptr + (b * C + c) * out_h * out_w

    # Bilinear scale factors (align_corners=False, like F.interpolate default)
    # out pixel i maps to in coordinate: (i + 0.5) * in_size / out_size - 0.5
    scale_h = in_h / out_h
    scale_w = in_w / out_w

    for oy in range(0, out_h, BLOCK):
        oy_off = oy + tl.arange(0, BLOCK)
        oy_mask = oy_off < out_h
        # source y coordinate
        sy = (oy_off + 0.5) * scale_h - 0.5
        sy0 = tl.floor(sy).to(tl.int32)
        sy1 = sy0 + 1
        fy = sy - sy0
        sy0 = tl.minimum(tl.maximum(sy0, 0), in_h - 1)
        sy1 = tl.minimum(tl.maximum(sy1, 0), in_h - 1)

        for ox in range(0, out_w, BLOCK):
            ox_off = ox + tl.arange(0, BLOCK)
            ox_mask = ox_off < out_w
            mask2d = oy_mask[:, None] & ox_mask[None, :]

            sx = (ox_off + 0.5) * scale_w - 0.5
            sx0 = tl.floor(sx).to(tl.int32)
            sx1 = sx0 + 1
            fx = sx - sx0
            sx0 = tl.minimum(tl.maximum(sx0, 0), in_w - 1)
            sx1 = tl.minimum(tl.maximum(sx1, 0), in_w - 1)

            # Load 2x2 neighborhood
            i00 = tl.load(in_base + sy0[:, None] * in_w + sx0[None, :], mask=mask2d, other=0.0)
            i01 = tl.load(in_base + sy0[:, None] * in_w + sx1[None, :], mask=mask2d, other=0.0)
            i10 = tl.load(in_base + sy1[:, None] * in_w + sx0[None, :], mask=mask2d, other=0.0)
            i11 = tl.load(in_base + sy1[:, None] * in_w + sx1[None, :], mask=mask2d, other=0.0)

            top = i00 * (1 - fx[None, :]) + i01 * fx[None, :]
            bot = i10 * (1 - fx[None, :]) + i11 * fx[None, :]
            val = top * (1 - fy[:, None]) + bot * fy[:, None]
            val = tl.minimum(val, 0.5)

            tl.store(out_base + oy_off[:, None] * out_w + ox_off[None, :], val, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x):
        out_h, out_w = self.size
        x = x.contiguous()
        b, c, in_h, in_w = x.shape
        out = torch.empty((b, c, out_h, out_w), device=x.device, dtype=x.dtype)
        grid = (b * c,)
        _interp_min_kernel[grid](
            x, out, in_h, in_w, out_h, out_w, c,
            BLOCK=32,
        )
        return out
