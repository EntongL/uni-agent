import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_kernel(
    input_ptr, out_ptr,
    batch_size, channels, height, width,
    ksize, stride, padding,
    out_h, out_w,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, out_h, out_w) location.
    # out is laid out as [batch, channels * ksize * ksize, out_h * out_w]
    b = tl.program_id(0)
    oh = tl.program_id(1)
    ow = tl.program_id(2)

    # input index for top-left of the window
    ih = oh * stride - padding
    iw = ow * stride - padding

    # For each channel and each (kh, kw) in the kernel window,
    # write the scalar value to out[b, c * ksize * ksize + kh * ksize + kw, oh * out_w + ow]
    for c in tl.range(0, channels):
        for kh in tl.range(0, ksize):
            for kw in tl.range(0, ksize):
                src_h = ih + kh
                src_w = iw + kw
                # gather value with padding (0 if out of bounds)
                in_bounds = (src_h >= 0) & (src_h < height) & (src_w >= 0) & (src_w < width)
                # clamp to valid range for safe indexing
                clamped_h = tl.maximum(tl.minimum(src_h, height - 1), 0)
                clamped_w = tl.maximum(tl.minimum(src_w, width - 1), 0)
                val = tl.load(input_ptr + b * channels * height * width
                              + c * height * width
                              + clamped_h * width + clamped_w)
                val = tl.where(in_bounds, val, 0.0)
                # output index: [batch, channels * ksize * ksize, out_h * out_w]
                out_idx = (b * channels * ksize * ksize
                           + c * ksize * ksize + kh * ksize + kw) * (out_h * out_w)
                           + oh * out_w + ow
                tl.store(out_ptr + out_idx, val)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, start: int, end: int, step: int, input_tensor: torch.Tensor):
        x = torch.arange(start, end, step, device=input_tensor.device, dtype=input_tensor.dtype)
        batch_size, channels, height, width = input_tensor.shape
        ksize = self.kernel_size
        stride = self.stride
        padding = self.padding
        out_h = (height + 2 * padding - ksize) // stride + 1
        out_w = (width + 2 * padding - ksize) // stride + 1
        out = torch.empty((batch_size, channels * ksize * ksize, out_h * out_w),
                          device=input_tensor.device, dtype=input_tensor.dtype)
        grid = (batch_size, out_h, out_w)
        _unfold_kernel[grid](
            input_tensor, out,
            batch_size, channels, height, width,
            ksize, stride, padding,
            out_h, out_w,
            BLOCK=1,
        )
        return x
