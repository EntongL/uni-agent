import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_unfold_kernel(
    x_ptr, out_ptr,
    batch, channels, height, width,
    kernel_size, dilation, padding, stride,
    out_h, out_w,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    pos = tl.program_id(2)
    oh = pos // out_w
    ow = pos % out_w

    ksize = kernel_size
    for kh in tl.range(0, ksize):
        for kw in tl.range(0, ksize):
            src_h = oh * stride - padding + kh * dilation
            src_w = ow * stride - padding + kw * dilation
            valid = (src_h >= 0) & (src_h < height) & (src_w >= 0) & (src_w < width)
            tril_ok = src_h >= src_w
            val = tl.load(
                x_ptr + ((b * channels + c) * height + src_h) * width + src_w,
                mask=valid & tril_ok,
                other=0.0,
            )
            out_idx = (
                (b * channels + c) * (ksize * ksize) + kh * ksize + kw
            ) * (out_h * out_w) + pos
            tl.store(out_ptr + out_idx, val)


class ModelNew(nn.Module):
    def __init__(self, input_size, kernel_size, dilation, padding, stride):
        super().__init__()
        self.input_size = input_size
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.stride = stride

    def forward(self, x):
        x = x.contiguous()
        batch, channels, height, width = x.shape
        ksize = self.kernel_size
        dilation = self.dilation
        padding = self.padding
        stride = self.stride
        out_h = (height + 2 * padding - dilation * (ksize - 1) - 1) // stride + 1
        out_w = (width + 2 * padding - dilation * (ksize - 1) - 1) // stride + 1
        out = torch.empty(
            (batch, channels * ksize * ksize, out_h * out_w),
            dtype=x.dtype, device=x.device,
        )
        grid = (batch, channels, out_h * out_w)
        _tril_unfold_kernel[grid](
            x, out,
            batch, channels, height, width,
            ksize, dilation, padding, stride,
            out_h, out_w,
            BLOCK=1,
        )
        return out
