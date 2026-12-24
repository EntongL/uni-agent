import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_conv1d_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, bias_ptr, out_ptr,
    in_channels, out_channels, width, kernel_size,
):
    b = tl.program_id(0)
    oc = tl.program_id(1)
    wo = tl.program_id(2)

    out_width = width - kernel_size + 1
    if wo >= out_width:
        return

    # Compute conv output at position (b, oc, wo)
    # out[b, oc, wo] = sum_ic sum_k weight[oc, ic, k] * softplus(x[b, ic, wo + k]) + conv_bias[oc] + bias[oc]
    total = 0.0
    for ic in range(0, in_channels):
        for k in range(0, kernel_size):
            w_val = tl.load(weight_ptr + oc * in_channels * kernel_size + ic * kernel_size + k)
            x_val = tl.load(x_ptr + b * in_channels * width + ic * width + wo + k)
            # softplus: log(1 + exp(x))
            sp_val = tl.log(1.0 + tl.exp(x_val))
            total += w_val * sp_val

    cb = tl.load(conv_bias_ptr + oc)
    mb = tl.load(bias_ptr + oc)

    tl.store(out_ptr + (b * out_channels + oc) * out_width + wo, total + cb + mb)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.softplus = nn.Softplus()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out_width = x.shape[2] - self.conv1d.kernel_size[0] + 1
        out = torch.empty(
            (x.shape[0], self.conv1d.out_channels, out_width),
            device=x.device, dtype=x.dtype,
        )
        grid = (x.shape[0], self.conv1d.out_channels, out_width)
        _softplus_conv1d_kernel[grid](
            x, self.conv1d.weight, self.conv1d.bias, self.bias, out,
            self.conv1d.in_channels, self.conv1d.out_channels, x.shape[2], self.conv1d.kernel_size[0],
        )
        return out
