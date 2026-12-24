import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _interpolate_gelu_kernel(
    x_ptr, out_ptr,
    N, C, H, W, scale_factor,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)

    # output spatial dims
    OH = tl.cdiv(H * scale_factor, BLOCK_H)
    OW = tl.cdiv(W * scale_factor, BLOCK_W)

    for oh in range(0, OH):
        for ow in range(0, OW):
            # output pixel coords (float, in output space)
            oy = (oh * BLOCK_H + tl.arange(0, BLOCK_H)).to(tl.float32)
            ox = (ow * BLOCK_W + tl.arange(0, BLOCK_W)).to(tl.float32)

            # map to input space: input_coord = (output_coord + 0.5) / scale - 0.5
            iy = (oy + 0.5) / scale_factor - 0.5
            ix = (ox + 0.5) / scale_factor - 0.5

            # bilinear grid corners
            iy0 = tl.floor(iy).to(tl.int32)
            ix0 = tl.floor(ix).to(tl.int32)
            iy1 = iy0 + 1
            ix1 = ix0 + 1

            # fractional parts
            fy = iy - iy0.to(tl.float32)
            fx = ix - ix0.to(tl.float32)

            # clamp indices to valid range [0, H-1] x [0, W-1]
            iy0c = tl.minimum(tl.maximum(iy0, 0), H - 1)
            iy1c = tl.minimum(tl.maximum(iy1, 0), H - 1)
            ix0c = tl.minimum(tl.maximum(ix0, 0), W - 1)
            ix1c = tl.minimum(tl.maximum(ix1, 0), W - 1)

            # base offset for this (n, c)
            base = (n * C + c).to(tl.int64) * H * W

            # load 4 corners
            v00 = tl.load(x_ptr + base + iy0c * W + ix0c)
            v01 = tl.load(x_ptr + base + iy0c * W + ix1c)
            v10 = tl.load(x_ptr + base + iy1c * W + ix0c)
            v11 = tl.load(x_ptr + base + iy1c * W + ix1c)

            # bilinear interp
            top = v00 + (v01 - v00) * fx
            bot = v10 + (v11 - v10) * fx
            val = top + (bot - top) * fy

            # gelu (tanh approximation)
            # 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
            inner = 0.7978845608028654 * (val + 0.044715 * val * val * val)
            # tanh via exp
            exp_val = tl.exp(-2.0 * tl.abs(inner))
            tanh_val = tl.where(inner >= 0, (1 - exp_val) / (1 + exp_val),
                                -(1 - exp_val) / (1 + exp_val))
            gelu_val = 0.5 * val * (1 + tanh_val)

            # store
            out_idx = base + oy.to(tl.int32) * (W * scale_factor).to(tl.int32) + ox.to(tl.int32)
            tl.store(out_ptr + out_idx, gelu_val.to(x_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        scale = self.scale_factor
        OH = int(H * scale)
        OW = int(W * scale)
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK_H = 32
        BLOCK_W = 32
        grid = (N, C)
        _interpolate_gelu_kernel[grid](
            x, out, N, C, H, W, scale,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
