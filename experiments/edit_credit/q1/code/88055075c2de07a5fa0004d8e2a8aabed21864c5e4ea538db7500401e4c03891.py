import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_maximum_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, bias_ptr, out_ptr,
    batch_size, in_channels, out_channels, in_width, out_width,
    kernel_size, padding, stride, dilation,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    # each program handles one (batch, out_channel) pair
    b = pid // out_channels
    oc = pid % out_channels

    w_offsets = tl.arange(0, BLOCK_W)
    out_mask = w_offsets < out_width

    # x layout: (batch, in_channels, in_width)
    x_base = x_ptr + b * in_channels * in_width

    # weight layout: (out_channels, in_channels, kernel_size)
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for ic in range(in_channels):
        for k in range(kernel_size):
            # input position for output index w:
            # in_pos = stride * w - padding + dilation * k
            in_pos = stride * w_offsets - padding + dilation * k
            in_mask = (in_pos >= 0) & (in_pos < in_width) & out_mask
            x_val = tl.load(x_base + ic * in_width + in_pos, mask=in_mask, other=0.0)
            w_val = tl.load(weight_ptr + oc * in_channels * kernel_size + ic * kernel_size + k)
            acc += x_val * w_val

    # add conv bias
    cb = tl.load(conv_bias_ptr + oc)
    acc += cb

    # maximum with bias
    bias_val = tl.load(bias_ptr + oc)
    result = tl.maximum(acc, bias_val)

    # out layout: (batch, out_channels, out_width)
    tl.store(out_ptr + (b * out_channels + oc) * out_width + w_offsets, result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        stride = self.conv.stride
        padding = self.conv.padding
        dilation = self.conv.dilation
        in_width = x.shape[2]
        out_width = (in_width + 2 * padding - dilation * (self.kernel_size - 1) - 1) // stride + 1
        out = torch.empty(
            (x.shape[0], self.out_channels, out_width),
            device=x.device, dtype=x.dtype,
        )
        batch_size = x.shape[0]
        grid = (batch_size * self.out_channels,)
        _conv1d_maximum_kernel[grid](
            x, self.conv.weight, self.conv.bias, self.bias, out,
            batch_size, self.in_channels, self.out_channels, in_width, out_width,
            self.kernel_size, padding, stride, dilation,
            BLOCK_W=triton.next_power_of_2(out_width),
        )
        return out
