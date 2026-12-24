import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leaky_relu_kernel(x, out,
                                batch_size, in_channels, in_h, in_w,
                                out_h, out_w,
                                kernel_size, stride, padding,
                                negative_slope):
    b = tl.program_id(0)
    c = tl.program_id(1)
    oh = tl.program_id(2)
    ow = tl.program_id(3)

    # input pointer for this batch/channel
    x_base = x + (b * in_channels + c) * in_h * in_w

    i_in_start_h = oh * stride - padding
    i_in_start_w = ow * stride - padding

    max_val = float('-inf')
    for kh in tl.range(kernel_size):
        ih = i_in_start_h + kh
        ih_valid = (ih >= 0) & (ih < in_h)
        for kw in tl.range(kernel_size):
            iw = i_in_start_w + kw
            valid = ih_valid & (iw >= 0) & (iw < in_w)
            offset = ih * in_w + iw
            val = tl.load(x_base + tl.where(valid, offset, 0))
            val_sel = tl.where(valid, val, float('-inf'))
            max_val = tl.maximum(max_val, val_sel)

    # leaky relu
    result = tl.where(max_val >= 0, max_val, negative_slope * max_val)
    out_offset = ((b * in_channels + c) * out_h + oh) * out_w + ow
    tl.store(out + out_offset, result)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        batch_size, in_channels, in_h, in_w = x.shape
        ks = self.kernel_size
        stride = self.stride
        padding = self.padding
        out_h = (in_h + 2 * padding - ks) // stride + 1
        out_w = (in_w + 2 * padding - ks) // stride + 1

        out = torch.empty((batch_size, in_channels, out_h, out_w), device=x.device, dtype=x.dtype)

        grid = (batch_size, in_channels, out_h, out_w)
        _maxpool_leaky_relu_kernel[grid](x, out,
                                          batch_size, in_channels, in_h, in_w,
                                          out_h, out_w,
                                          ks, stride, padding,
                                          0.01)
        return out
