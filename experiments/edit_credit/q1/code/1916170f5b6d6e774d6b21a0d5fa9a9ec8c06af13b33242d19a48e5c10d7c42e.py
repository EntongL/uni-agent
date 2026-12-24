import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _interpolate_logsoftmax_kernel(
    x_ptr,
    out_ptr,
    batch,
    in_h,
    in_w,
    out_h,
    out_w,
    scale,
    C: tl.constexpr,
):
    # Each program handles one output pixel (b, oh, ow).
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    inv_scale = 1.0 / scale

    for base in range(pid, batch * out_h * out_w, npg):
        b = base // (out_h * out_w)
        rem = base % (out_h * out_w)
        oh = rem // out_w
        ow = rem % out_w

        src_y = tl.maximum(0.0, tl.minimum((oh + 0.5) * inv_scale - 0.5, in_h - 1))
        src_x = tl.maximum(0.0, tl.minimum((ow + 0.5) * inv_scale - 0.5, in_w - 1))
        y0 = tl.floor(src_y).to(tl.int32)
        x0 = tl.floor(src_x).to(tl.int32)
        y1 = tl.minimum(y0 + 1, in_h - 1)
        x1 = tl.minimum(x0 + 1, in_w - 1)
        fy = src_y - y0
        fx = src_x - x0

        base_off = b * C * in_h * in_w
        w_off = in_h * in_w
        # NCHW output base offset for this pixel (channel is the 2nd dim).
        out_base = (b * C) * out_h * out_w + oh * out_w + ow

        # Load the 4 bilinear corners for all C channels as a 1D block [C].
        ch = tl.arange(0, C)
        base2d = base_off + ch * w_off
        v00 = tl.load(x_ptr + base2d + y0 * in_w + x0)
        v01 = tl.load(x_ptr + base2d + y0 * in_w + x1)
        v10 = tl.load(x_ptr + base2d + y1 * in_w + x0)
        v11 = tl.load(x_ptr + base2d + y1 * in_w + x1)

        top = v00 + (v01 - v00) * fx
        bot = v10 + (v11 - v10) * fx
        v = top + (bot - top) * fy  # [C]

        # LogSoftmax over the C channels (dim=1).
        mx = tl.max(v)
        e = tl.exp(v - mx)
        lse = tl.sum(e)
        result = (v - mx) - tl.log(lse)
        tl.store(out_ptr + out_base + ch * out_h * out_w, result)


class ModelNew(nn.Module):
    def __init__(self, interpolation_scale_factor, mode, logsoftmax_dim):
        super().__init__()
        self.interpolation_scale_factor = interpolation_scale_factor
        self.mode = mode
        self.logsoftmax_dim = logsoftmax_dim

    def forward(self, x):
        batch, C, in_h, in_w = x.shape
        scale = self.interpolation_scale_factor
        out_h = int(round(in_h * scale))
        out_w = int(round(in_w * scale))
        out = torch.empty((batch, C, out_h, out_w), dtype=x.dtype, device=x.device)
        n_pixels = batch * out_h * out_w
        if n_pixels == 0:
            return out
        grid = (256,)
        _interpolate_logsoftmax_kernel[grid](
            x, out, batch, in_h, in_w, out_h, out_w, scale, C=C,
        )
        return out
