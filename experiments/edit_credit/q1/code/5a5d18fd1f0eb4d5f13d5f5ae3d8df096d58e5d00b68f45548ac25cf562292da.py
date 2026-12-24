import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pixel_shuffle_sum_loop_kernel(x_ptr, out_ptr,
                                    batch_size, in_channels, height, width,
                                    upscale_factor, total_pixels, pixels_per_prog,
                                    BLOCK_C: tl.constexpr):
    r = upscale_factor
    out_h = height * r
    out_w = width * r

    pid = tl.program_id(0)
    start = pid * pixels_per_prog
    end = tl.minimum(start + pixels_per_prog, total_pixels)

    for pixel_idx in range(start, end):
        n = pixel_idx // (out_h * out_w)
        rem = pixel_idx % (out_h * out_w)
        oh = rem // out_w
        ow = rem % out_w

        h = oh // r
        w = ow // r
        i = oh % r
        j = ow % r

        num_c = in_channels // (r * r)
        base = n * in_channels * height * width

        total = tl.zeros((BLOCK_C,), dtype=x_ptr.dtype.element_ty)
        for c_start in range(0, num_c, BLOCK_C):
            c_idx = c_start + tl.arange(0, BLOCK_C)
            mask = c_idx < num_c
            ch = c_idx * r * r + i * r + j
            offsets = base + ch * height * width + h * width + w
            vals = tl.load(x_ptr + offsets, mask=mask, other=0)
            total += vals

        result = tl.sum(total, axis=0)
        out_idx = n * out_h * out_w + oh * out_w + ow
        tl.store(out_ptr + out_idx, result)


class ModelNew(nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.upscale_factor = upscale_factor

    def forward(self, x):
        batch_size, in_channels, height, width = x.shape
        r = self.upscale_factor
        out_h = height * r
        out_w = width * r
        out = torch.empty((batch_size, 1, out_h, out_w), device=x.device, dtype=x.dtype)

        total_pixels = batch_size * out_h * out_w
        NUM_PROGRAMS = 256
        pixels_per_prog = (total_pixels + NUM_PROGRAMS - 1) // NUM_PROGRAMS

        _pixel_shuffle_sum_loop_kernel[(NUM_PROGRAMS,)](
            x, out,
            batch_size, in_channels, height, width,
            r, total_pixels, pixels_per_prog,
            BLOCK_C=32,
        )
        return out
