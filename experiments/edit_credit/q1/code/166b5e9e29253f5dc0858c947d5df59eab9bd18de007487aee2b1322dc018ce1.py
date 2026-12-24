import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_erf_kernel(
    x_ptr, out_ptr,
    in_h, in_w, out_h, out_w,
    scale,
    N: tl.constexpr, C: tl.constexpr,
    BLOCK_C: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_c = tl.program_id(2)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    oh = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    ow = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    mask_h = oh < out_h
    mask_w = ow < out_w
    mask = mask_h[:, None] & mask_w[None, :]

    in_y = (oh * scale - 0.5) + 0.5
    in_x = (ow * scale - 0.5) + 0.5
    y0 = tl.minimum(tl.floor(in_y).to(tl.int32), in_h - 1)
    x0 = tl.minimum(tl.floor(in_x).to(tl.int32), in_w - 1)
    y1 = tl.minimum(y0 + 1, in_h - 1)
    x1 = tl.minimum(x0 + 1, in_w - 1)
    fy = (in_y - y0)[:, None]
    fx = (in_x - x0)[None, :]

    for n in range(0, N):
        base = (n * C + c)[:, None, None] * in_h
        v00 = tl.load(x_ptr + base + y0[None, :, None] * in_w + x0[None, None, :],
                      mask=mask[None, :, :], other=0.0)
        v01 = tl.load(x_ptr + base + y0[None, :, None] * in_w + x1[None, None, :],
                      mask=mask[None, :, :], other=0.0)
        v10 = tl.load(x_ptr + base + y1[None, :, None] * in_w + x0[None, None, :],
                      mask=mask[None, :, :], other=0.0)
        v11 = tl.load(x_ptr + base + y1[None, :, None] * in_w + x1[None, None, :],
                      mask=mask[None, :, :], other=0.0)
        top = v00 + (v01 - v00) * fx
        bot = v10 + (v11 - v10) * fx
        val = top + (bot - top) * fy
        result = tl.math.erf(val)
        out_base = (n * C + c)[:, None, None] * out_h
        tl.store(out_ptr + out_base + oh[None, :, None] * out_w + ow[None, None, :],
                 result, mask=mask[None, :, :])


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
        BLOCK_C = 8
        BLOCK_H = 32
        BLOCK_W = 32
        grid = (out_h // BLOCK_H, out_w // BLOCK_W, C // BLOCK_C)
        _upsample_erf_kernel[grid](
            x, out, H, W, out_h, out_w, scale,
            N=N, C=C, BLOCK_C=BLOCK_C, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
