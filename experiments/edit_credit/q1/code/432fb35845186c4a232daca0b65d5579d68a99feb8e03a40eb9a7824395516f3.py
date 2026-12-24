import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _tanh_relu_kernel(
    x_ptr, out_ptr,
    numel,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    result = tl.math.tanh(x)
    result = tl.maximum(result, 0.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, kernel_size, num_filters):
        super().__init__()
        self.input_channels = input_channels
        self.kernel_size = kernel_size
        self.num_filters = num_filters
        self.conv = nn.Conv2d(input_channels, num_filters, kernel_size)

    def forward(self, x):
        conv_out = F.conv2d(x, self.conv.weight, self.conv.bias)
        out = torch.empty_like(conv_out)
        numel = conv_out.numel()
        BLOCK = 1024
        grid = ((numel + BLOCK - 1) // BLOCK,)
        _tanh_relu_kernel[grid](conv_out, out, numel, BLOCK=BLOCK)
        return out
