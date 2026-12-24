import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pixel_shuffle_sum_kernel(
    x_ptr, out_ptr,
    in_channels, height, width,
    upscale,
    total_pixels,
):
    out_h = height * upscale
    out_w = width * upscale
    out_hw = out_h * out_w

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    c_out = in_channels // (upscale * upscale)
    stride_ch = height * width

    for idx in range(pid, total_pixels, num_progs):
        b = idx // out_hw
        rem = idx % out_hw
        oh = rem // out_w
        ow = rem % out_w

        in_h = oh // upscale
        in_w = ow // upscale
        base_ch = (oh % upscale) * upscale + (ow % upscale)

        total = tl.zeros((), dtype=x_ptr.dtype.element_ty)
        for k in range(0, c_out):
            ch = base_ch + k * upscale * upscale
            val = tl.load(x_ptr + b * in_channels * stride_ch + ch * stride_ch + in_h * width + in_w)
            total += val

        tl.store(out_ptr + idx, total)


class ModelNew(nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.upscale_factor = upscale_factor

    def forward(self, x):
        batch, in_channels, height, width = x.shape
        upscale = self.upscale_factor
        out_h = height * upscale
        out_w = width * upscale
        out = torch.empty((batch, 1, out_h, out_w), device=x.device, dtype=x.dtype)

        total_pixels = batch * out_h * out_w
        grid = (256,)
        _pixel_shuffle_sum_kernel[grid](
            x, out,
            in_channels, height, width,
            upscale,
            total_pixels,
            num_warps=1,
        )
        return out
