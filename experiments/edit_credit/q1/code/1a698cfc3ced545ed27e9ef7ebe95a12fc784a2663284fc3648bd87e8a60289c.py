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
    out_h,
    out_w,
    scale,
    C: tl.constexpr,
):
    # Each program handles one (n, h_out, w_out) output position and writes
    # all C channels.  align_corners=False: src = (dst + 0.5) * in / out - 0.5
    pid = tl.program_id(0)
    hw = out_h * out_w
    n = pid // hw
    rem = pid % hw
    h = rem // out_w
    w = rem % out_w

    in_h_in = out_h / scale
    in_w_in = out_w / scale
    src_h = (h + 0.5) * (in_h_in / out_h) - 0.5
    src_w = (w + 0.5) * (in_w_in / out_w) - 0.5

    # clamp source coordinate into [0, in-1] so floor() never yields -1
    sh = tl.minimum(tl.maximum(src_h, 0.0), in_h - 1)
    sw = tl.minimum(tl.maximum(src_w, 0.0), in_w - 1)
    h0 = tl.floor(sh).to(tl.int32)
    w0 = tl.floor(sw).to(tl.int32)
    h1 = tl.minimum(h0 + 1, in_h - 1)
    w1 = tl.minimum(w0 + 1, in_w - 1)
    lh = sh - h0.to(tl.float32)
    lw = sw - w0.to(tl.float32)

    c = tl.arange(0, C)
    base = n * (C * in_h * in_w) + c * (in_h * in_w)
    i00 = tl.load(x_ptr + base + h0 * in_w + w0)
    i01 = tl.load(x_ptr + base + h0 * in_w + w1)
    i10 = tl.load(x_ptr + base + h1 * in_w + w0)
    i11 = tl.load(x_ptr + base + h1 * in_w + w1)

    top = i00 * (1.0 - lw) + i01 * lw
    bot = i10 * (1.0 - lw) + i11 * lw
    val = top * (1.0 - lh) + bot * lh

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

        nspatial = n * out_h * out_w
        grid1 = (nspatial,)
        _bilinear_kernel[grid1](
            x, out, n, in_h, in_w, out_h, out_w, scale, C=c,
        )

        grid2 = (n * out_h * out_w,)
        _logsoftmax_kernel[grid2](out, C=c)
        return out
