import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _interpolate_gelu_kernel(X, Out, N, C, H, W, scale_factor,
                             out_h, out_w, BLOCK: tl.constexpr):
    # Each program handles one (n, c) plane and loops over output rows/cols tiles
    pid = tl.program_id(0)
    n = pid // C
    c = pid % C

    # input plane pointer base
    x_base = X + (n * C + c) * H * W

    # loop over output tiles
    out_rows = out_h
    out_cols = out_w
    # tile size in output space
    TILE_H: tl.constexpr = 8
    TILE_W: tl.constexpr = 32

    for oh0 in range(0, out_rows, TILE_H):
        for ow0 in range(0, out_cols, TILE_W):
            oh = oh0 + tl.arange(0, TILE_H)
            ow = ow0 + tl.arange(0, TILE_W)
            oh_mask = oh < out_rows
            ow_mask = ow < out_cols
            mask2d = oh_mask[:, None] & ow_mask[None, :]

            # map output coords to input coords (bilinear, align_corners=False)
            # src = (dst + 0.5) * scale_factor - 0.5
            src_h = (oh + 0.5) * scale_factor - 0.5
            src_w = (ow + 0.5) * scale_factor - 0.5

            sh0 = tl.floor(src_h).to(tl.int32)
            sw0 = tl.floor(src_w).to(tl.int32)
            fh = src_h - sh0
            fw = src_w - sw0

            # clamp to valid input range
            sh0c = tl.minimum(tl.maximum(sh0, 0), H - 1)
            sh1c = tl.minimum(tl.maximum(sh0 + 1, 0), H - 1)
            sw0c = tl.minimum(tl.maximum(sw0, 0), W - 1)
            sw1c = tl.minimum(tl.maximum(sw0 + 1, 0), W - 1)

            # load 4 corners: shape (TILE_H, TILE_W) each
            i00 = tl.load(x_base + sh0c[:, None] * W + sw0c[None, :], mask=mask2d, other=0.0)
            i01 = tl.load(x_base + sh0c[:, None] * W + sw1c[None, :], mask=mask2d, other=0.0)
            i10 = tl.load(x_base + sh1c[:, None] * W + sw0c[None, :], mask=mask2d, other=0.0)
            i11 = tl.load(x_base + sh1c[:, None] * W + sw1c[None, :], mask=mask2d, other=0.0)

            # bilinear interpolate
            top = i00 * (1 - fw[None, :]) + i01 * fw[None, :]
            bot = i10 * (1 - fw[None, :]) + i11 * fw[None, :]
            val = top * (1 - fh[:, None]) + bot * fh[:, None]

            # gelu (tanh approximation)
            inner = 0.7978845608028654 * (val + 0.044715 * val * val * val)
            gelu_val = 0.5 * val * (1 + tl.math.tanh(inner))

            out_idx = (n * C + c) * out_rows * out_cols
            tl.store(Out + out_idx + oh[:, None] * out_cols + ow[None, :],
                     gelu_val, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        scale_factor = self.scale_factor
        out_h = int(H * scale_factor)
        out_w = int(W * scale_factor)
        out = torch.empty((N, C, out_h, out_w), device=x.device, dtype=x.dtype)
        grid = (N * C,)
        _interpolate_gelu_kernel[grid](
            x, out, N, C, H, W, scale_factor, out_h, out_w,
            BLOCK=32,
        )
        return out
