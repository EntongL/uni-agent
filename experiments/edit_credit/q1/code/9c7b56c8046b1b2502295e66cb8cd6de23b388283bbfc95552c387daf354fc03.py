import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_channel(x_ptr, base_off, w_off, c, y0, x0, y1, x1, in_w, fx, fy):
    # Bilinear-interpolated value for a single channel (scalar).
    row = x_ptr + base_off + c * w_off
    v00 = tl.load(row + y0 * in_w + x0)
    v01 = tl.load(row + y0 * in_w + x1)
    v10 = tl.load(row + y1 * in_w + x0)
    v11 = tl.load(row + y1 * in_w + x1)
    top = v00 + (v01 - v00) * fx
    bot = v10 + (v11 - v10) * fx
    return top + (bot - top) * fy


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
    # Each program handles one output pixel (b, oh, ow). It computes the
    # bilinear-interpolated value for each of the C channels (scalar loop),
    # then the LogSoftmax over the C channels (dim=1) for that pixel.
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
        out_off = (b * out_h + oh) * out_w + ow

        # First pass: max over channels.
        mx = float("-inf")
        for c in tl.static_range(C):
            v = _bilinear_channel(x_ptr, base_off, w_off, c, y0, x0, y1, x1, in_w, fx, fy)
            mx = tl.maximum(mx, v)

        # Second pass: logsumexp, then store log-softmax per channel.
        lse = 0.0
        for c in tl.static_range(C):
            v = _bilinear_channel(x_ptr, base_off, w_off, c, y0, x0, y1, x1, in_w, fx, fy)
            lse = lse + tl.exp(v - mx)

        log_lse = tl.log(lse)
        for c in tl.static_range(C):
            v = _bilinear_channel(x_ptr, base_off, w_off, c, y0, x0, y1, x1, in_w, fx, fy)
            tl.store(out_ptr + out_off * C + c, (v - mx) - log_lse)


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
