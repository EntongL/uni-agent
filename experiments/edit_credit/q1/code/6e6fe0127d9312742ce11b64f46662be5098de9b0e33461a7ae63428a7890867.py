import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _relu_kernel(x_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.maximum(x, 0.0)
    tl.store(x_ptr + offs, x, mask=mask)


@triton.jit
def _min_kernel(x_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.minimum(x, 0.5)
    tl.store(x_ptr + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, layer_config):
        super().__init__()
        # Build the conv stack exactly like the reference (nn.Conv2d holds weights/biases
        # as parameters, so they are moved by model.npu()). The convolutions run via F.conv2d
        # (the hardware conv op); the ReLU and final minimum(x, 0.5) are implemented with
        # real Triton kernels.
        self.layers = nn.ModuleList()
        self.layers.append(nn.Conv2d(in_channels, out_channels, kernel_size,
                                     stride=stride, padding=padding))
        for _ in range(layer_config[0]):
            self.layers.append(nn.Conv2d(out_channels, out_channels, kernel_size,
                                         stride=1, padding=padding))

    def _relu_inplace(self, x):
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _relu_kernel[grid](x, n, BLOCK_SIZE=BLOCK_SIZE)
        return x

    def forward(self, x):
        for i, conv in enumerate(self.layers):
            x = F.conv2d(x, conv.weight, conv.bias, stride=conv.stride,
                         padding=conv.padding, dilation=conv.dilation,
                         groups=conv.groups)
            if i != len(self.layers) - 1:
                x = self._relu_inplace(x)
        # final torch.minimum(x, 0.5)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _min_kernel[grid](x, n, BLOCK_SIZE=BLOCK_SIZE)
        return x
