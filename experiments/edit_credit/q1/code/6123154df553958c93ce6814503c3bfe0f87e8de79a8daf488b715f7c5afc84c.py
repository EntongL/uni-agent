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
    out_py = tl.program_id(2)
    out_px = tl.program_id(3)

    # starting position in input (with padding offset)
    in_start_h = out_py * stride - padding
    in_start_w = out_px * stride - padding

    base = x + (batch * in_channels + channel) * in_h * in_w

    max_val = float('-inf')
    for kh in tl.range(kernel_size):
        h_in = in_start_h + kh
        h_ok = (h_in >= 0) & (h_in < in_h)
        for kw in tl.range(kernel_size):
            w_in = in_start_w + kw
            ok = h_ok & (w_in >= 0) & (w_in < in_w)
            val = tl.load(base + (h_in * in_w + w_in), mask=ok, other=float('-inf'))
            max_val = tl.maximum(max_val, val)

    # leaky relu
    result = tl.maximum(max_val, negative_slope * max_val)
    out_ptr = out + (batch * in_channels + channel) * out_h * out_w + out_py * out_w + out_px
    tl.store(out_ptr, result)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.negative_slope = 0.01  # default LeakyReLU slope

    def forward(self, x):
        batch_size, in_channels, in_h, in_w = x.shape
        k = self.kernel_size
        s = self.stride
        p = self.padding
        out_h = (in_h + 2 * p - k) // s + 1
        out_w = (in_w + 2 * p - k) // s + 1
        out = torch.empty((batch_size, in_channels, out_h, out_w), device=x.device, dtype=x.dtype)

        grid = (batch_size, in_channels, out_h, out_w)
        _maxpool_leaky_relu_kernel[grid](x, out,
                                          batch_size, in_channels, in_h, in_w,
                                          out_h, out_w,
                                          k, s, p,
                                          self.negative_slope)
        return out
