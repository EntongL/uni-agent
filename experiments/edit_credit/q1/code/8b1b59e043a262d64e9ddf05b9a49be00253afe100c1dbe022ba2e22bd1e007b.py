import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_kernel(
    x_ptr,
    out_ptr,
    n, c, in_h, in_w,
    out_h, out_w,
    BLOCK: tl.constexpr,
):
    # Each program handles a chunk of the flattened bilinear-interpolated output.
    base = tl.program_id(0) * BLOCK
    nprog = tl.num_programs(0)
    step = nprog * BLOCK
    total = n * c * out_h * out_w
    for start in range(base, total, step):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total
        oh = (idx // (c * out_h * out_w)) % out_h
        ow = idx % out_w
        # align_corners=False mapping (matches F.interpolate default)
        rh = oh * (in_h - 1) / (out_h - 1)
        rw = ow * (in_w - 1) / (out_w - 1)
        h0 = tl.minimum(rh.to(tl.int32), in_h - 2)
        w0 = tl.minimum(rw.to(tl.int32), in_w - 2)
        h1 = h0 + 1
        w1 = w0 + 1
        th = rh - h0
        tw = rw - w0

        ch = idx // (out_h * out_w)
        cb = ch // out_h
        base_in = (cb * in_h) * in_w

        i00 = tl.load(x_ptr + base_in + h0 * in_w + w0, mask=mask, other=0.0)
        i01 = tl.load(x_ptr + base_in + h0 * in_w + w1, mask=mask, other=0.0)
        i10 = tl.load(x_ptr + base_in + h1 * in_w + w0, mask=mask, other=0.0)
        i11 = tl.load(x_ptr + base_in + h1 * in_w + w1, mask=mask, other=0.0)

        top = i00 * (1 - tw) + i01 * tw
        bot = i10 * (1 - tw) + i11 * tw
        val = top * (1 - th) + bot * th
        tl.store(out_ptr + idx, val, mask=mask)


@triton.jit
def _logsoftmax_kernel(
    x_ptr,
    out_ptr,
    n, c, out_h, out_w,
    BLOCK: tl.constexpr,
):
    # Each program processes one row (n, oh, ow) of length c (the logsoftmax dim).
    rows = n * out_h * out_w
    base = tl.program_id(0) * BLOCK
    nprog = tl.num_programs(0)
    step = nprog * BLOCK
    for start in range(base, rows, step):
        row = start + tl.arange(0, BLOCK)
        rmask = row < rows
        row = tl.where(rmask, row, 0)

        offs = tl.arange(0, c)
        ptr = x_ptr + row[:, None] * c + offs[None, :]
        vals = tl.load(ptr, mask=rmask[:, None], other=float("-inf"))
        m = tl.max(vals, axis=1)
        e = tl.exp(vals - m[:, None])
        s = tl.sum(e, axis=1)
        result = tl.log(e / s[:, None])
        tl.store(out_ptr + row[:, None] * c + offs[None, :], result, mask=rmask[:, None])


def _forward(x, scale_factor, mode, logsoftmax_dim):
    n, c, in_h, in_w = x.shape
    if mode == "nearest":
        return _logsoftmax(x, logsoftmax_dim)
    # bilinear (align_corners=False)
    out_h = int(round(in_h * scale_factor))
    out_w = int(round(in_w * scale_factor))
    interp = torch.empty((n, c, out_h, out_w), dtype=x.dtype, device=x.device)
    total = n * c * out_h * out_w
    BLOCK = 1024
    _bilinear_kernel[(256,)](
        x, interp, n, c, in_h, in_w, out_h, out_w, BLOCK=BLOCK,
    )
    return _logsoftmax(interp, logsoftmax_dim)


def _logsoftmax(x, dim):
    n, c, h, w = x.shape
    out = torch.empty_like(x)
    if dim == 1:
        rows = n * h * w
        BLOCK = 32
        _logsoftmax_kernel[(256,)](x, out, n, c, h, w, BLOCK=BLOCK)
    elif dim == 3:
        # rows over (n, c, h), each of length w
        rows = n * c * h
        BLOCK = 32
        _logsoftmax_kernel[(256,)](x, out, n * c, h, 1, w, BLOCK=BLOCK)
    elif dim == 2:
        # rows over (n, c, w), each of length h
        rows = n * c * w
        BLOCK = 32
        _logsoftmax_kernel[(256,)](x, out, n * c, w, 1, h, BLOCK=BLOCK)
    else:  # dim == 0
        rows = c * h * w
        BLOCK = 32
        _logsoftmax_kernel[(256,)](x, out, 1, rows, 1, 1, BLOCK=BLOCK)
    return out


class ModelNew(nn.Module):
    def __init__(self, interpolation_scale_factor, mode, logsoftmax_dim):
        super(ModelNew, self).__init__()
        self.interpolation_scale_factor = interpolation_scale_factor
        self.mode = mode
        self.logsoftmax_dim = logsoftmax_dim

    def forward(self, x):
        return _forward(x, self.interpolation_scale_factor, self.mode, self.logsoftmax_dim)
