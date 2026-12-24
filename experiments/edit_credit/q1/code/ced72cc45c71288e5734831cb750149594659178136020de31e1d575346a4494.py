import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _maximum_kernel(conv_out_ptr, bias_ptr, out_ptr, out_channels, out_width,
                    BL: tl.constexpr):
    b = tl.program_id(0)
    oc = tl.program_id(1)

    l = tl.arange(0, BL)
    l_mask = l < out_width

    conv_val = tl.load(conv_out_ptr + (b * out_channels + oc) * out_width + l,
                       mask=l_mask, other=0.0)
    b_val = tl.load(bias_ptr + oc)
    result = tl.maximum(conv_val, b_val)

    tl.store(out_ptr + (b * out_channels + oc) * out_width + l, result, mask=l_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.width = 256
        self.out_width = 256 - kernel_size + 1

    def forward(self, x):
        conv_out = F.conv1d(
            x,
            self.conv.weight,
            self.conv.bias,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )
        out = torch.empty_like(conv_out)
        BL = 256
        grid = (x.shape[0], self.out_channels)
        _maximum_kernel[grid](
            conv_out, self.bias, out,
            self.out_channels, self.out_width, BL,
        )
        return out
