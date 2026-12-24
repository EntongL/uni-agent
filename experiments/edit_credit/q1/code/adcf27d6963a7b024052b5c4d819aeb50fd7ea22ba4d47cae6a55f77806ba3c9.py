import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pixel_shuffle_sum_kernel(
    x_ptr, out_ptr,
    in_channels, height, width,
    upscale,
):
    pid = tl.program_id(0)
    out_h = height * upscale
    out_w = width * upscale
    out_hw = out_h * out_w

    b = pid // out_hw
    rem = pid % out_hw
    oh = rem // out_w
    ow = rem % out_w

    in_h = oh // upscale
    in_w = ow // upscale
    base_ch = (oh % upscale) * upscale + (ow % upscale)

    c_out = in_channels // (upscale * upscale)
    stride_ch = height * width

    total = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for k in range(0, c_out):
        ch = base_ch + k * upscale * upscale
        val = tl.load(x_ptr + b * in_channels * stride_ch + ch * stride_ch + in_h * width + in_w)
        total += val

    tl.store(out_ptr + b * out_h * out_w + oh * out_w + ow, total)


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

        grid = (batch * out_h * out_w,)
        _pixel_shuffle_sum_kernel[grid](
            x, out,
            in_channels, height, width,
            upscale,
            num_warps=1,
        )
        return out
