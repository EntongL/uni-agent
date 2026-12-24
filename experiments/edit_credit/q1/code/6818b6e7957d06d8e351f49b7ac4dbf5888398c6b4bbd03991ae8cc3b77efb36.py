import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _softplus_conv1d_bias_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, out_bias_ptr, out_ptr,
    in_channels, out_channels, width, kernel_size, batch_size,
    block_w: tl.constexpr
):
    pid = tl.program_id(0)
    b = pid
    out_width = width - kernel_size + 1
    w_offs = tl.arange(0, block_w)
    w_mask = w_offs < out_width

    # Compute softplus for all input channels, store to a local buffer via registers
    # Then do conv1d for all output channels
    # Load input and compute softplus
    # x shape: (batch, in_channels, width)
    # We need x_sp[ic, w] for ic in [0,3), w in [0, width)

    for oc in range(out_channels):
        result = tl.zeros((block_w,), dtype=tl.float32)
        for ic in range(in_channels):
            for k in range(kernel_size):
                w_val = tl.load(weight_ptr + oc * in_channels * kernel_size + ic * kernel_size + k)
                x_raw = tl.load(x_ptr + b * in_channels * width + ic * width + w_offs + k, mask=w_mask, other=0.0)
                x_sp = tl.log(1.0 + tl.exp(x_raw))
                result += w_val * x_sp
        cbias = tl.load(conv_bias_ptr + oc)
        result += cbias
        obias = tl.load(out_bias_ptr + oc)
        result += obias
        tl.store(out_ptr + b * out_channels * out_width + oc * out_width + w_offs, result, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.softplus = nn.Softplus()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch_size, in_channels, width = x.shape
        kernel_size = self.conv1d.kernel_size[0]
        out_width = width - kernel_size + 1

        out = torch.empty(batch_size, self.conv1d.out_channels, out_width, device=x.device, dtype=x.dtype)
        block_w = 256
        grid = (batch_size,)
        _softplus_conv1d_bias_kernel[grid](
            x, self.conv1d.weight, self.conv1d.bias, self.bias, out,
            in_channels, self.conv1d.out_channels, width, kernel_size, batch_size,
            block_w=block_w,
        )

        return out
