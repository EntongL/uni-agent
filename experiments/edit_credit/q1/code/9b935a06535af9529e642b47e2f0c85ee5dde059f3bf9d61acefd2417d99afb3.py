import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_erf_kernel(
    x_ptr, out_ptr,
    in_h, in_w, out_h, out_w,
    channels,
    scale,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, channel) slice, looping over output pixels.
    b = tl.program_id(0)
    c = tl.program_id(1)

    base = (b * channels + c) * in_h * in_w
    out_base = (b * channels + c) * out_h * out_w

    # Loop over output rows and columns in tiles.
    for oh in range(0, out_h):
        for ow in range(0, out_w):
            # bilinear upsample with scale factor (float)
            ih = oh / scale
            iw = ow / scale
            h0 = ih.to(tl.int32)
            w0 = iw.to(tl.int32)
            h1 = tl.minimum(h0 + 1, in_h - 1)
            w1 = tl.minimum(w0 + 1, in_w - 1)
            dh = ih - h0
            dw = iw - w0

            v00 = tl.load(x_ptr + base + h0 * in_w + w0)
            v01 = tl.load(x_ptr + base + h0 * in_w + w1)
            v10 = tl.load(x_ptr + base + h1 * in_w + w0)
            v11 = tl.load(x_ptr + base + h1 * in_w + w1)

            top = v00 + (v01 - v00) * dw
            bot = v10 + (v11 - v10) * dw
            val = top + (bot - top) * dh

            tl.store(out_ptr + out_base + oh * out_w + ow, val)


def _erf(x):
    # Abramowitz-Stegun approximation for erf
    sign = tl.where(x < 0, -1.0, 1.0)
    ax = tl.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                - 0.284496736) * t + 0.254829592) * t * tl.exp(-(ax * ax))
    return sign * y


@triton.jit
def _upsample_erf_v2(
    x_ptr, out_ptr,
    in_h, in_w, out_h, out_w,
    channels,
    scale,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, channel) slice.
    b = tl.program_id(0)
    c = tl.program_id(1)

    base = (b * channels + c) * in_h * in_w
    out_base = (b * channels + c) * out_h * out_w

    for oh in range(0, out_h):
        for ow in range(0, out_w):
            ih = oh / scale
            iw = ow / scale
            h0 = ih.to(tl.int32)
            w0 = iw.to(tl.int32)
            h1 = tl.minimum(h0 + 1, in_h - 1)
            w1 = tl.minimum(w0 + 1, in_w - 1)
            dh = ih - h0
            dw = iw - w0

            v00 = tl.load(x_ptr + base + h0 * in_w + w0)
            v01 = tl.load(x_ptr + base + h0 * in_w + w1)
            v10 = tl.load(x_ptr + base + h1 * in_w + w0)
            v11 = tl.load(x_ptr + base + h1 * in_w + w1)

            top = v00 + (v01 - v00) * dw
            bot = v10 + (v11 - v10) * dw
            val = top + (bot - top) * dh

            # erf via polynomial
            s = tl.where(val < 0, -1.0, 1.0)
            ax = tl.abs(val)
            t = 1.0 / (1.0 + 0.3275911 * ax)
            y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                        - 0.284496736) * t + 0.254829592) * t * tl.exp(-(ax * ax))
            tl.store(out_ptr + out_base + oh * out_w + ow, s * y)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        b, c, h, w = x.shape
        scale = self.scale_factor
        out_h = int(h * scale)
        out_w = int(w * scale)
        out = torch.empty((b, c, out_h, out_w), device=x.device, dtype=x.dtype)
        grid = (b, c)
        _upsample_erf_v2[grid](
            x, out, h, w, out_h, out_w, c, scale,
            BLOCK=1,
        )
        return out
