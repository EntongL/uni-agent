import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_erf_kernel(
    x_ptr, out_ptr,
    in_h, in_w, out_h, out_w,
    C,
    total,
    scale,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    n = offs // (C * out_h * out_w)
    rem = offs % (C * out_h * out_w)
    c = rem // (out_h * out_w)
    hw = rem % (out_h * out_w)
    oh = hw // out_w
    ow = hw % out_w
    in_y = (oh * scale - 0.5) + 0.5
    in_x = (ow * scale - 0.5) + 0.5
    y0 = tl.minimum(tl.floor(in_y).to(tl.int32), in_h - 1)
    x0 = tl.minimum(tl.floor(in_x).to(tl.int32), in_w - 1)
    y1 = tl.minimum(y0 + 1, in_h - 1)
    x1 = tl.minimum(x0 + 1, in_w - 1)
    fy = in_y - y0
    fx = in_x - x0
    base = (n * C + c) * in_h
    v00 = tl.load(x_ptr + base + y0 * in_w + x0, mask=mask, other=0.0)
    v01 = tl.load(x_ptr + base + y0 * in_w + x1, mask=mask, other=0.0)
    v10 = tl.load(x_ptr + base + y1 * in_w + x0, mask=mask, other=0.0)
    v11 = tl.load(x_ptr + base + y1 * in_w + x1, mask=mask, other=0.0)
    top = v00 + (v01 - v00) * fx
    bot = v10 + (v11 - v10) * fx
    val = top + (bot - top) * fy
    result = tl.math.erf(val)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        scale = self.scale_factor
        out_h = int(H * scale)
        out_w = int(W * scale)
        out = torch.empty((N, C, out_h, out_w), device=x.device, dtype=x.dtype)
        total = N * C * out_h * out_w
        BLOCK = 4096
        grid = (total // BLOCK,)
        _upsample_erf_kernel[grid](
            x, out, H, W, out_h, out_w, C, total, scale,
            BLOCK=BLOCK,
        )
        return out
