import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bias_tanh_relu_kernel(
    x_ptr, b_ptr, out_ptr,
    OF, OH, OW, numel,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    # of index for bias lookup: (offs // (OH*OW)) % OF
    of_idx = (offs // (OH * OW)) % OF
    bias = tl.load(b_ptr + of_idx, mask=mask, other=0.0)
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    result = x + bias
    result = tl.math.tanh(result)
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
        conv_out = F.conv2d(x, self.conv.weight, None)
        out = torch.empty_like(conv_out)
        OF = self.num_filters
        OH, OW = conv_out.shape[2], conv_out.shape[3]
        numel = conv_out.numel()
        BLOCK = 1024
        grid = ((numel + BLOCK - 1) // BLOCK,)
        _bias_tanh_relu_kernel[grid](conv_out, self.conv.bias, out,
                                     OF, OH, OW, numel, BLOCK=BLOCK)
        return out
