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
    batch = tl.program_id(0)
    channel = tl.program_id(1)
    out_h_pos = tl.program_id(2)
    out_w_pos = tl.program_id(3)

    # input spatial origin for this output pixel
    in_h_start = out_h_pos * stride - padding
    in_w_start = out_w_pos * stride - padding

    base = x + (batch * in_channels + channel) * in_h * in_w

    best = float('-inf')
    for kh in tl.range(kernel_size):
        h_in = in_h_start + kh
        for kw in tl.range(kernel_size):
            w_in = in_w_start + kw
            h_valid = (h_in >= 0) & (h_in < in_h)
            w_valid = (w_in >= 0) & (w_in < in_w)
            valid = h_valid & w_valid
            val = tl.load(base + h_in * in_w + w_in, mask=valid, other=float('-inf'))
            best = tl.maximum(best, val)

    # leaky relu
    result = tl.where(best >= 0, best, best * negative_slope)
    out_ptr = out + ((batch * in_channels + channel) * out_h + out_h_pos) * out_w + out_w_pos
    tl.store(out_ptr, result)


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
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding
        out_h = (in_h + 2 * padding - kernel_size) // stride + 1
        out_w = (in_w + 2 * padding - kernel_size) // stride + 1
        out = torch.empty((batch_size, in_channels, out_h, out_w), device=x.device, dtype=x.dtype)
        grid = (batch_size, in_channels, out_h, out_w)
        _maxpool_leaky_relu_kernel[grid](x, out,
                                         batch_size, in_channels, in_h, in_w,
                                         out_h, out_w,
                                         kernel_size, stride, padding,
                                         0.01)
        return out
