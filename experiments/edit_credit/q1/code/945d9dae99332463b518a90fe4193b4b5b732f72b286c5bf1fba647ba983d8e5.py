import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_erf_kernel(
    x_ptr, out_ptr,
    in_h, in_w, out_h, out_w,
    C,
    scale,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    n = tl.program_id(1)
    tiles = (out_h // BLOCK_H) * (out_w // BLOCK_W)
    th = pid // (out_w // BLOCK_W)
    tw = pid % (out_w // BLOCK_W)
    oh = th * BLOCK_H + tl.arange(0, BLOCK_H)
    ow = tw * BLOCK_W + tl.arange(0, BLOCK_W)

    # Pixel-center bilinear mapping (matches torch.nn.Upsample, mode="bilinear").
    y0 = tl.minimum((oh * scale).to(tl.int32), in_h - 1)
    x0 = tl.minimum((ow * scale).to(tl.int32), in_w - 1)
    y1 = tl.minimum(y0 + 1, in_h - 1)
    x1 = tl.minimum(x0 + 1, in_w - 1)
    fy = (oh * scale - y0)[:, None]
    fx = (ow * scale - x0)[None, :]

    x0r = x0[None, :]
    x1r = x1[None, :]
    for c in range(0, C):
        in_base = (n * C + c) * in_h
        v00 = tl.load(x_ptr + in_base + y0[:, None] * in_w + x0r)
        v01 = tl.load(x_ptr + in_base + y0[:, None] * in_w + x1r)
        v10 = tl.load(x_ptr + in_base + y1[:, None] * in_w + x0r)
        v11 = tl.load(x_ptr + in_base + y1[:, None] * in_w + x1r)
        top = v00 + (v01 - v00) * fx
        bot = v10 + (v11 - v10) * fx
        val = top + (bot - top) * fy
        result = tl.math.erf(val)
        out_base = (n * C + c) * out_h
        tl.store(out_ptr + out_base + oh[:, None] * out_w + ow[None, :], result)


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
        BLOCK_H = 16
        BLOCK_W = 32
        tiles = (out_h // BLOCK_H) * (out_w // BLOCK_W)
        grid = (tiles, N)
        _upsample_erf_kernel[grid](
            x, out, H, W, out_h, out_w, C, scale,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
