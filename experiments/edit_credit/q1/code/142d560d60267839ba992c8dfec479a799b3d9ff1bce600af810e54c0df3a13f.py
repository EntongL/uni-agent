import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_01_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    step = npg * BLOCK_SIZE
    base = pid * BLOCK_SIZE
    r = tl.arange(0, BLOCK_SIZE)
    while base < n_elements:
        offs = base + r
        mask = offs < n_elements
        x = tl.load(X + offs, mask=mask)
        y = tl.minimum(tl.maximum(x, 0.0), 1.0)
        tl.store(OUT + offs, y, mask=mask)
        base += step


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        if isinstance(kernel_size, (tuple, list)):
            self.kh, self.kw = int(kernel_size[0]), int(kernel_size[1])
        else:
            self.kh = self.kw = int(kernel_size)
        if isinstance(stride, (tuple, list)):
            self.stride_h, self.stride_w = int(stride[0]), int(stride[1])
        else:
            self.stride_h = self.stride_w = int(stride)
        if isinstance(padding, (tuple, list)):
            self.pad_h, self.pad_w = int(padding[0]), int(padding[1])
        else:
            self.pad_h = self.pad_w = int(padding)
        if isinstance(dilation, (tuple, list)):
            self.dil_h, self.dil_w = int(dilation[0]), int(dilation[1])
        else:
            self.dil_h = self.dil_w = int(dilation)
        self.has_bias = bool(bias)

        self.conv2d = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding,
            dilation=dilation, bias=bias
        )

    def forward(self, x):
        conv_out = self.conv2d(x)
        out = torch.empty_like(conv_out)
        n = conv_out.numel()
        if n > 0:
            BLOCK_SIZE = 1024
            grid = (256,)
            _clamp_01_kernel[grid](conv_out, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
