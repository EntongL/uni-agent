import torch
import torch.nn as nn
import triton
import triton.language as tl


def _as_list(v):
    if isinstance(v, (tuple, list)):
        return int(v[0]), int(v[1])
    return int(v), int(v)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = _as_list(kernel_size)
        self.stride = _as_list(stride)
        self.padding = _as_list(padding)
        self.output_padding = _as_list(output_padding)
        self.conv_transpose = nn.ConvTranspose2d(
            self.in_channels, self.out_channels, self.kernel_size,
            stride=self.stride, padding=self.padding, output_padding=self.output_padding,
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return self._forward(x)

    def _forward(self, x):
        x = self.conv_transpose(x)
        x = x + self.bias
        x = torch.cumsum(x, dim=1)
        return x


def get_inputs():
    return [torch.randn(128, 3, 32, 32)]


def get_init_inputs():
    return [3, 16, 3, 2, 1, 1, (16, 1, 1)]
