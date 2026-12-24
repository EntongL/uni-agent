import torch
import torch.nn as nn
import torch.nn.functional as F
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
def _add_bias_kernel(x_ptr, bias_ptr, out_ptr, out_channels, width, block_w: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // out_channels
    oc = pid % out_channels
    w_offs = tl.arange(0, block_w)
    w_mask = w_offs < width
    x = tl.load(x_ptr + b * out_channels * width + oc * width + w_offs, mask=w_mask, other=0.0)
    bias_val = tl.load(bias_ptr + oc)
    result = x + bias_val
    tl.store(out_ptr + b * out_channels * width + oc * width + w_offs, result, mask=w_mask)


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

        # Step 1: softplus via Triton
        sp_out = torch.empty_like(x)
        n_elements = x.numel()
        block_size = 1024
        grid_sp = (triton.cdiv(n_elements, block_size),)
        _softplus_kernel[grid_sp](x, sp_out, n_elements, block_size=block_size)

        # Step 2: conv1d via PyTorch (uses NPU native implementation)
        conv_out = F.conv1d(sp_out, self.conv1d.weight, self.conv1d.bias, stride=1, padding=0)

        # Step 3: add bias via Triton
        out = torch.empty_like(conv_out)
        block_w = 256
        grid_bias = (batch_size * self.conv1d.out_channels,)
        _add_bias_kernel[grid_bias](
            conv_out, self.bias, out,
            self.conv1d.out_channels, out_width,
            block_w=block_w,
        )

        return out
