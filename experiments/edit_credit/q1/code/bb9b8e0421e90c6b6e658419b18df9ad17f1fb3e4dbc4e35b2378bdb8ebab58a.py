import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_maximum_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, bias_ptr, out_ptr,
    batch_size, in_channels, out_channels, width, kernel_size,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    # each program handles one (batch, out_channel) pair
    b = pid // out_channels
    oc = pid % out_channels

    w_offsets = tl.arange(0, BLOCK_W)
    w_mask = w_offsets < width

    # input row for this batch: shape (in_channels, width)
    # x layout: (batch, in_channels, width)
    x_base = x_ptr + b * in_channels * width

    # accumulate over in_channels and kernel_size
    # weight layout: (out_channels, in_channels, kernel_size)
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for ic in range(in_channels):
        for k in range(kernel_size):
            # input position: w + k - (kernel_size - 1)  (valid conv, no padding)
            in_pos = w_offsets + k - (kernel_size - 1)
            in_mask = (in_pos >= 0) & (in_pos < width)
            x_val = tl.load(x_base + ic * width + in_pos, mask=in_mask, other=0.0)
            w_val = tl.load(weight_ptr + oc * in_channels * kernel_size + ic * kernel_size + k)
            acc += x_val * w_val

    # add conv bias
    cb = tl.load(conv_bias_ptr + oc)
    acc += cb

    # maximum with bias
    bias_val = tl.load(bias_ptr + oc * 1)
    result = tl.maximum(acc, bias_val)

    out_pos = w_offsets
    out_mask = out_pos < width
    tl.store(out_ptr + (b * out_channels + oc) * width + out_pos, result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty(
            (x.shape[0], self.out_channels, x.shape[2]),
            device=x.device, dtype=x.dtype,
        )
        batch_size = x.shape[0]
        width = x.shape[2]
        grid = (batch_size * self.out_channels,)
        _conv1d_maximum_kernel[grid](
            x, self.conv.weight, self.conv.bias, self.bias, out,
            batch_size, self.in_channels, self.out_channels, width, self.kernel_size,
            BLOCK_W=triton.next_power_of_2(width),
        )
        return out
