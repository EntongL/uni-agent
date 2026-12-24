import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_kernel(
    x_ptr, out_ptr,
    n, c, h, w, oh, ow,
    scale,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # grid = n * oh * ow ; one program per (n, out_h, out_w), loop over channels
    # out_w varies fastest
    out_w = pid % ow
    tmp = pid // ow
    out_h = tmp % oh
    n_idx = tmp // oh

    src_base = x_ptr + (n_idx * c * h * w)
    dst_base = out_ptr + (n_idx * c * oh * ow)

    # source coordinates (align_corners=False, scale_factor based)
    y = (out_h + 0.5) * scale - 0.5
    x = (out_w + 0.5) * scale - 0.5

    y0 = tl.floor(y).to(tl.int32)
    x0 = tl.floor(x).to(tl.int32)
    y1 = y0 + 1
    x1 = x0 + 1

    y0 = tl.minimum(tl.maximum(y0, 0), h - 1)
    y1 = tl.minimum(tl.maximum(y1, 0), h - 1)
    x0 = tl.minimum(tl.maximum(x0, 0), w - 1)
    x1 = tl.minimum(tl.maximum(x1, 0), w - 1)

    wy1 = y - tl.floor(y)
    wx1 = x - tl.floor(x)
    wy0 = 1.0 - wy1
    wx0 = 1.0 - wx1

    for c0 in range(0, c, BLOCK):
        c_off = c0 + tl.arange(0, BLOCK)
        mask = c_off < c
        # source layout [c, h, w]
        base = src_base + c_off[:, None] * (h * w)
        v00 = tl.load(base + y0 * w + x0, mask=mask, other=0.0)
        v01 = tl.load(base + y0 * w + x1, mask=mask, other=0.0)
        v10 = tl.load(base + y1 * w + x0, mask=mask, other=0.0)
        v11 = tl.load(base + y1 * w + x1, mask=mask, other=0.0)
        top = v00 * wx0 + v01 * wx1
        bot = v10 * wx0 + v11 * wx1
        val = top * wy0 + bot * wy1
        tl.store(dst_base + c_off * (oh * ow) + out_h * ow + out_w, val, mask=mask)


@triton.jit
def _logsoftmax_kernel(
    out_ptr,
    n, c, oh, ow,
    BLOCK: tl.constexpr,
):
    # dim=1 logsoftmax. grid over n*oh*ow ; each program handles one row of length c
    pid = tl.program_id(0)
    ow_ = pid % ow
    tmp = pid // ow
    oh_ = tmp % oh
    n_idx = tmp // oh

    base = out_ptr + (n_idx * c * oh * ow) + oh_ * ow + ow_
    # row is contiguous over c
    row = tl.load(base + tl.arange(0, BLOCK), mask=tl.arange(0, BLOCK) < c, other=float('-inf'))
    m = tl.max(row, axis=0)
    e = tl.exp(row - m)
    s = tl.sum(e, axis=0)
    res = e / s
    tl.store(base + tl.arange(0, BLOCK), tl.log(res), mask=tl.arange(0, BLOCK) < c)


class ModelNew(nn.Module):
    def __init__(self, interpolation_scale_factor, mode, logsoftmax_dim):
        super().__init__()
        self.interpolation_scale_factor = interpolation_scale_factor
        self.mode = mode
        self.logsoftmax_dim = logsoftmax_dim

    def forward(self, x):
        n, c, h, w = x.shape
        scale = self.interpolation_scale_factor
        oh = int(h * scale)
        ow = int(w * scale)
        out = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)

        _bilinear_kernel[(n * oh * ow,)](
            x, out, n, c, h, w, oh, ow, scale,
            BLOCK=32, num_warps=4,
        )

        _logsoftmax_kernel[(n * oh * ow,)](
            out, n, c, oh, ow,
            BLOCK=triton.next_power_of_2(c), num_warps=4,
        )
        return out
