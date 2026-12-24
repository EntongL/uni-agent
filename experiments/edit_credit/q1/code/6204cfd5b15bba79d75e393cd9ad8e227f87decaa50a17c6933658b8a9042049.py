import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _relu_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, tl.maximum(x, 0.0), mask=mask)


@triton.jit
def _min_clamp_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.5)
    tl.store(out_ptr + offs, tl.minimum(x, 0.5), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, layer_config):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.layer_config = layer_config
        self.n_layers = 1 + layer_config[0]
        layers = []
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=True))
        for i in range(layer_config[0]):
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size, stride=1, padding=padding, bias=True))
        self.convs = nn.ModuleList(layers)

    def forward(self, x):
        x = x.contiguous()
        for i, conv in enumerate(self.convs):
            x = F.conv2d(x, conv.weight, conv.bias,
                         stride=self.stride if i == 0 else 1,
                         padding=self.padding)
            numel = x.numel()
            BLOCK = 1024
            grid = ((numel + BLOCK - 1) // BLOCK,)
            out = torch.empty_like(x)
            _relu_kernel[grid](x, out, numel, BLOCK=BLOCK)
            x = out
        numel = x.numel()
        BLOCK = 1024
        grid = ((numel + BLOCK - 1) // BLOCK,)
        out = torch.empty_like(x)
        _min_clamp_kernel[grid](x, out, numel, BLOCK=BLOCK)
        return out
