import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _interpolate_gelu_kernel(
    x_ptr, out_ptr,
    H, W,          # input spatial dims
    scale,         # scale factor (float)
    C,             # channels
    out_h, out_w,  # output spatial dims (int)
    BLOCK: tl.constexpr,
):
    # Each program handles one (n, c) slice and loops over output rows/cols
    n = tl.program_id(0)
    c = tl.program_id(1)

    # base pointer for this (n, c)
    # x layout: (N, C, H, W)
    x_base = x_ptr + (n * C + c) * H * W
    out_base = out_ptr + (n * C + c) * out_h * out_w

    # loop over output pixels in blocks
    total = out_h * out_w
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        oh = idx // out_w
        ow = idx % out_w

        # bilinear sampling coords in input space
        # output pixel (oh, ow) maps to input coord:
        # src = (oh + 0.5) * scale - 0.5
        src_h = (oh + 0.5) * scale - 0.5
        src_w = (ow + 0.5) * scale - 0.5

        # clamp to [0, H-1] / [0, W-1]
        src_h = tl.minimum(tl.maximum(src_h, 0.0), H - 1.0)
        src_w = tl.minimum(tl.maximum(src_w, 0.0), W - 1.0)

        h0 = tl.floor(src_h).to(tl.int32)
        w0 = tl.floor(src_w).to(tl.int32)
        h1 = tl.minimum(h0 + 1, H - 1)
        w1 = tl.minimum(w0 + 1, W - 1)

        fh = src_h - h0
        fw = src_w - w0

        # load 4 neighbors
        v00 = tl.load(x_base + h0 * W + w0, mask=mask, other=0.0)
        v01 = tl.load(x_base + h0 * W + w1, mask=mask, other=0.0)
        v10 = tl.load(x_base + h1 * W + w0, mask=mask, other=0.0)
        v11 = tl.load(x_base + h1 * W + w1, mask=mask, other=0.0)

        # bilinear interp
        top = v00 * (1 - fw) + v01 * fw
        bot = v10 * (1 - fw) + v11 * fw
        val = top * (1 - fh) + bot * fh

        # gelu (tanh approximation)
        # gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        inner = 0.7978845608028654 * (val + 0.044715 * val * val * val)
        # tanh via exp: tanh(z) = (exp(2z) - 1) / (exp(2z) + 1)
        exp_val = tl.exp(2.0 * inner)
        tanh_val = (exp_val - 1.0) / (exp_val + 1.0)
        result = 0.5 * val * (1.0 + tanh_val)

        tl.store(out_base + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        N, C, H, W = x.shape
        scale = self.scale_factor
        out_h = int(H * scale)
        out_w = int(W * scale)
        out = torch.empty((N, C, out_h, out_w), device=x.device, dtype=x.dtype)

        BLOCK = 1024
        grid = (N, C)
        _interpolate_gelu_kernel[grid](
            x, out, H, W, scale, C, out_h, out_w,
            BLOCK=BLOCK,
        )
        return out
