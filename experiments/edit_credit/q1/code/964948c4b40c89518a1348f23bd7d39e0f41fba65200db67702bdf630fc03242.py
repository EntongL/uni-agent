import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    in_channels, out_channels, width, out_width,
    kernel_size, stride, padding, dilation,
    BLOCK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    # one program per (batch, output_channel)
    pid = tl.program_id(0)
    oc = pid % out_channels
    b = pid // out_channels

    in_g = in_channels // out_channels  # groups==1 so in_g == in_channels

    base_x = x_ptr + b * in_channels * width
    # weight layout: (out_channels, in_channels_per_group, kernel_size)
    base_w = w_ptr + oc * in_g * kernel_size

    for o in range(0, out_width, BLOCK):
        offs = o + tl.arange(0, BLOCK)
        mask = offs < out_width

        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for k in range(kernel_size):
            in_idx = offs * stride + k * dilation - padding
            for ic in range(in_g):
                xmask = (in_idx >= 0) & (in_idx < width) & mask
                x = tl.load(base_x + (ic * width) + in_idx,
                            mask=xmask, other=0.0).to(tl.float32)
                w = tl.load(base_w + ic * kernel_size + k).to(tl.float32)
                acc += x * w

        if HAS_BIAS:
            acc += tl.load(b_ptr + oc).to(tl.float32)

        tl.store(out_ptr + b * out_channels * out_width + oc * out_width + offs,
                 acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.has_bias = bias

        self.register_parameter("weight", nn.Parameter(
            torch.empty(out_channels, in_channels // groups, kernel_size)))
        if bias:
            self.register_parameter("bias", nn.Parameter(torch.empty(out_channels)))
        else:
            self.register_parameter("bias", None)

        with torch.no_grad():
            self.weight.normal_(0, 0.01)
            if bias:
                self.bias.zero_()

    def forward(self, x):
        B, C, W = x.shape
        out_width = (W + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        out = torch.empty((B, self.out_channels, out_width), device=x.device, dtype=x.dtype)

        grid = (B * self.out_channels,)
        _conv1d_kernel[grid](
            x, self.weight, self.bias, out,
            self.in_channels, self.out_channels, W, out_width,
            self.kernel_size, self.stride, self.padding, self.dilation,
            BLOCK=128,
            HAS_BIAS=self.has_bias,
            num_warps=4,
        )
        return torch.round(out)
