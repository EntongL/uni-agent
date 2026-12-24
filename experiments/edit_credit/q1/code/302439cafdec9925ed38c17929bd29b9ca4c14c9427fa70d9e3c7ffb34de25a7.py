import torch
import torch.nn as nn
import triton
import triton.language as tl


def _scalar(v):
    if isinstance(v, (tuple, list)):
        return v[0]
    return v


@triton.jit
def _conv1d_maximum_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, bias_ptr, out_ptr,
    in_width, out_width,
    IN_CHANNELS: tl.constexpr,
    OUT_CHANNELS: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    PADDING: tl.constexpr,
    STRIDE: tl.constexpr,
    DILATION: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // OUT_CHANNELS
    oc = pid % OUT_CHANNELS

    w_offsets = tl.arange(0, BLOCK_W)
    out_mask = w_offsets < out_width

    x_base = x_ptr + b * IN_CHANNELS * in_width

    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for ic in tl.range(IN_CHANNELS):
        for k in tl.range(KERNEL_SIZE):
            in_pos = STRIDE * w_offsets - PADDING + DILATION * k
            in_mask = (in_pos >= 0) & (in_pos < in_width) & out_mask
            x_val = tl.load(x_base + ic * in_width + in_pos, mask=in_mask, other=0.0).to(tl.bfloat16).to(tl.float32)
            w_val = tl.load(weight_ptr + oc * IN_CHANNELS * KERNEL_SIZE + ic * KERNEL_SIZE + k).to(tl.bfloat16).to(tl.float32)
            acc += x_val * w_val

    cb = tl.load(conv_bias_ptr + oc)
    acc += cb

    bias_val = tl.load(bias_ptr + oc)
    result = tl.maximum(acc, bias_val)

    tl.store(out_ptr + (b * OUT_CHANNELS + oc) * out_width + w_offsets, result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        stride = _scalar(self.conv.stride)
        padding = _scalar(self.conv.padding)
        dilation = _scalar(self.conv.dilation)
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
            in_width, out_width,
            IN_CHANNELS=self.in_channels,
            OUT_CHANNELS=self.out_channels,
            KERNEL_SIZE=self.kernel_size,
            PADDING=padding,
            STRIDE=stride,
            DILATION=dilation,
            BLOCK_W=triton.next_power_of_2(out_width),
        )
        return out
