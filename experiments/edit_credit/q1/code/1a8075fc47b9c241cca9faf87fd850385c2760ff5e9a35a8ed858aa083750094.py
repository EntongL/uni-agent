import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_transpose1d_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    batch_size, in_channels, out_channels, width,
    kernel_size, stride, padding, output_padding,
    out_width,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    # each program handles one (batch, out_channel)
    oc = pid % out_channels
    b = pid // out_channels

    w_offsets = tl.arange(0, BLOCK_W)
    w_mask = w_offsets < out_width

    acc = tl.zeros([BLOCK_W], dtype=tl.float32)

    for ic in range(in_channels):
        for k in range(kernel_size):
            # output position o maps to input position:
            # o = i*stride - padding + k  =>  i = (o + padding - k) / stride
            # valid when (o + padding - k) % stride == 0 and 0 <= i < width
            num = w_offsets + padding - k
            valid = (num % stride == 0) & (num >= 0)
            i = num // stride
            i_valid = valid & (i < width)
            x_val = tl.load(
                x_ptr + (b * in_channels + ic) * width + i,
                mask=i_valid, other=0.0,
            )
            w_val = tl.load(weight_ptr + (oc * in_channels + ic) * kernel_size + k)
            acc += x_val * w_val

    bias_val = tl.load(bias_ptr + oc)
    result = tl.minimum(tl.maximum(acc, 0.0), 1.0) + bias_val
    tl.store(
        out_ptr + (b * out_channels + oc) * out_width + w_offsets,
        result, mask=w_mask,
    )


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch_size, in_channels, width = x.shape
        out_width = (width - 1) * self.stride + self.kernel_size - 2 * self.padding + self.output_padding
        out = torch.empty((batch_size, self.out_channels, out_width), device=x.device, dtype=torch.float32)
        BLOCK_W = 64
        grid = (batch_size * self.out_channels,)
        _conv_transpose1d_kernel[grid](
            x, self.weight, self.bias, out,
            batch_size, in_channels, self.out_channels, width,
            self.kernel_size, self.stride, self.padding, self.output_padding,
            out_width,
            BLOCK_W=BLOCK_W,
        )
        return out
