import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_amax_kernel(x_ptr, out_ptr, num_channels, height, width,
                       BLOCK: tl.constexpr):
    # Each program handles one (batch, pixel) where pixel = h*width + w
    batch = tl.program_id(0)
    pixel = tl.program_id(1)
    # x layout: [batch, num_channels, height, width]
    # element (batch, c, pixel) is at batch*num_channels*height*width + c*height*width + pixel
    stride_c = height * width
    base = batch * num_channels * stride_c + pixel
    acc = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for c in range(0, num_channels):
        val = tl.load(x_ptr + base + c * stride_c)
        acc = tl.maximum(acc, val)
    acc = tl.maximum(acc, 0.0)
    # out layout: [batch, 1, height, width] -> (batch, pixel)
    tl.store(out_ptr + batch * stride_c + pixel, acc)


class ModelNew(nn.Module):
    def __init__(self, num_channels):
        super().__init__()
        self.num_channels = num_channels

    def forward(self, x):
        x = x.contiguous()
        batch, num_channels, height, width = x.shape
        out = torch.empty((batch, 1, height, width), dtype=x.dtype, device=x.device)
        grid = (batch, height * width)
        _relu_amax_kernel[grid](x, out, num_channels, height, width,
                                BLOCK=1024)
        return out
