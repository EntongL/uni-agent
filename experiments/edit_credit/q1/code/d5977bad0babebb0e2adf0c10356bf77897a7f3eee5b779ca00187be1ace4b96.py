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
    # int64 coordinates: BiSheng loses low bits on large int32 index math,
    # corrupting the gather addresses. Force 64-bit everywhere.
    oh = (th * BLOCK_H + tl.arange(0, BLOCK_H)).to(tl.int64)
    ow = (tw * BLOCK_W + tl.arange(0, BLOCK_W)).to(tl.int64)

    in_h64 = in_h.to(tl.int64)
    in_w64 = in_w.to(tl.int64)
    C64 = C.to(tl.int64)
    scale64 = tl.full([1], scale, tl.int64)

    y0 = tl.minimum(oh * scale64, in_h64 - 1)
    x0 = tl.minimum(ow * scale64, in_w64 - 1)
    y1 = tl.minimum(y0 + 1, in_h64 - 1)
    x1 = tl.minimum(x0 + 1, in_w64 - 1)
    fy = (oh * scale64 - y0).to(tl.float32)[:, None]
    fx = (ow * scale64 - x0).to(tl.float32)[None, :]

    x0r = x0[None, :]
    x1r = x1[None, :]
    for c in range(0, C):
        c64 = tl.full([1], c, tl.int64)
        in_base = (n * C64 + c64) * in_h64
        v00 = tl.load(x_ptr + in_base + y0[:, None] * in_w64 + x0r)
        v01 = tl.load(x_ptr + in_base + y0[:, None] * in_w64 + x1r)
        v10 = tl.load(x_ptr + in_base + y1[:, None] * in_w64 + x0r)
        v11 = tl.load(x_ptr + in_base + y1[:, None] * in_w64 + x1r)
        top = v00 + (v01 - v00) * fx
        bot = v10 + (v11 - v10) * fx
        val = top + (bot - top) * fy
        result = tl.math.erf(val)
        out_base = (n * C64 + c64) * out_h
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
