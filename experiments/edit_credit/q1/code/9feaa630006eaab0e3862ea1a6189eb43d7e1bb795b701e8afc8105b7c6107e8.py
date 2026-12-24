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
    BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr,
):
    pid_hw = tl.program_id(0)
    pid_nc = tl.program_id(1)
    # iterate over n and c in tiles
    n_start = (pid_nc // (C // BLOCK_C)) * BLOCK_N
    c_start = (pid_nc % (C // BLOCK_C)) * BLOCK_C
    for n in range(n_start, n_start + BLOCK_N):
        for c in range(c_start, c_start + BLOCK_C):
            for hw_off in range(0, out_h * out_w, BLOCK_HW):
                hw = hw_off + tl.arange(0, BLOCK_HW)
                mask_hw = hw < out_h * out_w
                # output pixel (oh, ow)
                oh = hw // out_w
                ow = hw % out_w
                # bilinear: input coords
                in_y = (oh * scale - 0.5) + 0.5
                in_x = (ow * scale - 0.5) + 0.5
                y0 = tl.minimum(tl.floor(in_y).to(tl.int32), in_h - 1)
                x0 = tl.minimum(tl.floor(in_x).to(tl.int32), in_w - 1)
                y1 = tl.minimum(y0 + 1, in_h - 1)
                x1 = tl.minimum(x0 + 1, in_w - 1)
                fy = in_y - y0
                fx = in_x - x0
                base = ((n * C + c) * in_h)
                v00 = tl.load(x_ptr + base + y0 * in_w + x0, mask=mask_hw, other=0.0)
                v01 = tl.load(x_ptr + base + y0 * in_w + x1, mask=mask_hw, other=0.0)
                v10 = tl.load(x_ptr + base + y1 * in_w + x0, mask=mask_hw, other=0.0)
                v11 = tl.load(x_ptr + base + y1 * in_w + x1, mask=mask_hw, other=0.0)
                top = v00 + (v01 - v00) * fx
                bot = v10 + (v11 - v10) * fx
                val = top + (bot - top) * fy
                result = tl.math.erf(val)
                out_off = ((n * C + c) * out_h) + hw
                tl.store(out_ptr + out_off, result, mask=mask_hw)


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
        BLOCK_N = 4
        BLOCK_C = 8
        BLOCK_HW = 256
        grid = (out_h * out_w // BLOCK_HW, (N // BLOCK_N) * (C // BLOCK_C))
        _upsample_erf_kernel[grid](
            x, out, H, W, out_h, out_w, scale,
            N=N, C=C, BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW,
        )
        return out
