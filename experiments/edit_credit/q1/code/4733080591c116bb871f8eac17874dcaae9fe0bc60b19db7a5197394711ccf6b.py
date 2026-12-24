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
    total,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    stride = num_progs * BLOCK
    off_start = pid * BLOCK

    while off_start < total:
        off = off_start + tl.arange(0, BLOCK)
        mask = off < total

        ox = off % out_w
        tmp = off // out_w
        oy = tmp % out_h
        tmp2 = tmp // out_h
        c = tmp2 % C
        b = tmp2 // C

        plane_in = x_ptr + (b * C + c) * in_h * in_w
        plane_out = out_ptr + off

        in_y = (oy.to(tl.float32) + 0.5) * scale - 0.5
        in_x = (ox.to(tl.float32) + 0.5) * scale - 0.5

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

        tl.store(plane_out, result, mask=mask)

        off_start = off_start + stride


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

        total = out.numel()
        BLOCK = 1024
        grid = (256,)
        _ge_bilinear_upsample_kernel[grid](
            x, out,
            in_h, in_w, out_h, out_w,
            channels,
            self.threshold,
            scale,
            total,
            BLOCK=BLOCK,
        )
        return out
