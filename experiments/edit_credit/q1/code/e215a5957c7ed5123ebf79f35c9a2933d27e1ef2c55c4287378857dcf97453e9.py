import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _max_kernel(
    x_ptr, bias_ptr, out_ptr,
    out_channels, out_width,
    BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    oc = tl.program_id(1)
    w_off = tl.arange(0, BLOCK_W)
    w_mask = w_off < out_width

    x_val = tl.load(x_ptr + (b * out_channels + oc) * out_width + w_off,
                    mask=w_mask, other=0.0)
    b_val = tl.load(bias_ptr + oc)
    result = tl.maximum(x_val, b_val)
    tl.store(out_ptr + (b * out_channels + oc) * out_width + w_off,
             result, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.width = 256

    def forward(self, x):
        conv_out = F.conv1d(
            x, self.conv.weight, self.conv.bias,
            self.conv.stride, self.conv.padding,
            self.conv.dilation, self.conv.groups,
        )
        out_width = self.width - self.kernel_size + 1
        out = torch.empty_like(conv_out)
        grid = (x.shape[0], self.out_channels)
        _max_kernel[grid](
            conv_out, self.bias, out,
            self.out_channels, out_width,
            BLOCK_W=256,
        )
        return out
