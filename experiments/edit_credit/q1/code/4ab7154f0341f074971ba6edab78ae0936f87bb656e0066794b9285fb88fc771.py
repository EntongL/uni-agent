import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_kernel(x_ptr, out_ptr, n_elements, block_size: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * block_size + tl.arange(0, block_size)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    result = tl.log(1.0 + tl.exp(x))
    tl.store(out_ptr + offs, result, mask=mask)


@triton.jit
def _conv1d_kernel_v2(x_ptr, weight_ptr, conv_bias_ptr, out_bias_ptr, out_ptr,
                       in_channels, out_channels, width, kernel_size, batch_size,
                       block_w: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // out_channels
    oc = pid % out_channels

    out_width = width - kernel_size + 1
    w_offs = tl.arange(0, block_w)
    w_mask = w_offs < out_width

    result = tl.zeros((block_w,), dtype=tl.float32)

    for ic in range(in_channels):
        for k in range(kernel_size):
            w_val = tl.load(weight_ptr + oc * in_channels * kernel_size + ic * kernel_size + k)
            x_slice = tl.load(x_ptr + b * in_channels * width + ic * width + w_offs + k, mask=w_mask, other=0.0)
            result += w_val * x_slice

    cbias = tl.load(conv_bias_ptr + oc)
    result += cbias

    obias = tl.load(out_bias_ptr + oc)
    result += obias

    tl.store(out_ptr + b * out_channels * out_width + oc * out_width + w_offs, result, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv_weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        self.conv_bias = nn.Parameter(torch.randn(out_channels))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch_size, in_channels, width = x.shape
        out_width = width - self.kernel_size + 1

        sp_out = torch.empty_like(x)
        n_elements = x.numel()
        block_size = 1024
        grid_sp = (triton.cdiv(n_elements, block_size),)
        _softplus_kernel[grid_sp](x, sp_out, n_elements, block_size=block_size)

        out = torch.empty(batch_size, self.out_channels, out_width, device=x.device, dtype=x.dtype)
        block_w = 256
        grid_conv = (batch_size * self.out_channels,)
        _conv1d_kernel_v2[grid_conv](
            sp_out, self.conv_weight, self.conv_bias, self.bias, out,
            in_channels, self.out_channels, width, self.kernel_size, batch_size,
            block_w=block_w,
        )

        return out
