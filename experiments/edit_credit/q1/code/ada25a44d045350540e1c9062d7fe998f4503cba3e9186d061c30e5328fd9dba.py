import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv1d_maximum_kernel(conv_ptr, cb_ptr, out_ptr, numel, C_OUT: tl.constexpr, BLK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    m = offs < numel
    a = tl.load(conv_ptr + offs, mask=m, other=0.0)
    cb = tl.load(cb_ptr + (offs % C_OUT), mask=m, other=0.0)
    tl.store(out_ptr + offs, tl.maximum(a, cb), mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = 1
        self.padding = 0
        self.dilation = 1
        self.groups = 1
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        if x is None:
            return torch.empty((0,), device="cpu", dtype=torch.float32)

        conv = F.conv1d(
            x,
            self.conv.weight,
            self.conv.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )
        out = conv.contiguous()
        cb = self.bias.contiguous()

        numel = out.numel()
        C_OUT = self.out_channels
        BLK = 1024
        grid = (triton.cdiv(numel, BLK),)
        _conv1d_maximum_kernel[grid](out, cb, out, numel, C_OUT, BLK)
        return out
