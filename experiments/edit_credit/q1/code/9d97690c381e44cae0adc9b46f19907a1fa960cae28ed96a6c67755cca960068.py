import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_kernel(
    x_ptr,
    out_ptr,
    batch,
    in_h,
    in_w,
    scale,
    C: tl.constexpr,
):
    # Each program handles one (n, h_out, w_out) output position and writes
    # all C channels.  out index -> input float coord via F.interpolate
    # align_corners=False: src = dst * in / out - 0.5
    pid = tl.program_id(0)
    # map pid -> (n, h, w) in row-major over the spatial output grid
    hw = in_h * in_w  # output spatial size (since scale applied)
    n = pid // hw
    rem = pid % hw
    h = rem // in_w
    w = rem % in_w

    out_h = in_h
    out_w = in_w
    src_h = (h + 0.5) * (out_h / in_h) - 0.5
    src_w = (w + 0.5) * (out_w / in_w) - 0.5
    # note: in_h here is the OUTPUT dim; recompute using scale for input dims
    # input dims: in_h_in = out_h / scale
    in_h_in = out_h / scale
    in_w_in = out_w / scale
    src_h = (h + 0.5) * (out_h / in_h_in) - 0.5
    src_w = (w + 0.5) * (out_w / in_w_in) - 0.5

    h0 = tl.minimum(tl.floor(src_h).to(tl.int32), in_h_in - 1)
    w0 = tl.minimum(tl.floor(src_w).to(tl.int32), in_w_in - 1)
    h1 = tl.minimum(h0 + 1, in_h_in - 1)
    w1 = tl.minimum(w0 + 1, in_w_in - 1)
    h0f = h0.to(tl.float32)
    w0f = w0.to(tl.float32)
    h1f = h1.to(tl.float32)
    w1f = w1.to(tl.float32)
    lh = src_h - h0f
    lw = src_w - w0f

    # base offset for this (n, channel, h, w)
    c = tl.arange(0, C)
    base = n * (C * in_h_in * in_w_in) + c * (in_h_in * in_w_in)
    i00 = tl.load(x_ptr + base + h0f * in_w_in + w0f)
    i01 = tl.load(x_ptr + base + h0f * in_w_in + w1f)
    i10 = tl.load(x_ptr + base + h1f * in_w_in + w0f)
    i11 = tl.load(x_ptr + base + h1f * in_w_in + w1f)

    top = i00 * (1.0 - lw) + i01 * lw
    bot = i10 * (1.0 - lw) + i11 * lw
    val = top * (1.0 - lh) + bot * lh

    # store to output: shape (N, C, out_h, out_w)
    out_base = n * (C * out_h * out_w) + c * (out_h * out_w) + h * out_w + w
    tl.store(out_ptr + out_base, val)


@triton.jit
def _logsoftmax_kernel(
    out_ptr,
    C: tl.constexpr,
):
    # Each program handles one (n, h, w) output position. LogSoftmax over the
    # C channels (dim=1, contiguous).  x' = x - logsumexp(x)
    pid = tl.program_id(0)
    c = tl.arange(0, C)
    base = pid * C + c
    x = tl.load(out_ptr + base)
    mx = tl.max(x, axis=0)
    # logsumexp = mx + log(sum(exp(x - mx)))
    s = tl.exp(x - mx)
    lse = mx + tl.log(tl.sum(s, axis=0))
    res = x - lse
    tl.store(out_ptr + base, res)


class ModelNew(nn.Module):
    def __init__(self, interpolation_scale_factor, mode, logsoftmax_dim):
        super().__init__()
        self.interpolation_scale_factor = interpolation_scale_factor
        self.mode = mode
        self.logsoftmax_dim = logsoftmax_dim

    def forward(self, x):
        scale = float(self.interpolation_scale_factor)
        n, c, in_h, in_w = x.shape
        out_h = int(round(in_h * scale))
        out_w = int(round(in_w * scale))
        out = torch.empty((n, c, out_h, out_w), dtype=x.dtype, device=x.device)

        # Bilinear gather.  One program per output spatial position (n, h, w).
        nspatial = n * out_h * out_w
        grid1 = (nspatial,)
        _bilinear_kernel[grid1](
            x, out, n, out_h, out_w, scale, C=c,
        )

        # LogSoftmax over channels (dim=1, length c, contiguous).
        # One program per (n, h, w) position.
        grid2 = (n * out_h * out_w,)
        _logsoftmax_kernel[grid2](out, C=c)
        return out
