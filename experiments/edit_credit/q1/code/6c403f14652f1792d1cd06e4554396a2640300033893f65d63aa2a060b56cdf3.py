import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _softplus_kernel(
    x_ptr, out_ptr, numel,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < numel
    x_vals = tl.load(x_ptr + off, mask=mask, other=0.0)
    # nn.Softplus: log(1 + exp(x)) for x <= 20, x for x > 20
    sp = tl.log(1.0 + tl.exp(x_vals))
    sp = tl.where(x_vals > 20.0, x_vals, sp)
    tl.store(out_ptr + off, sp, mask=mask)


@triton.jit
def _add_bias_kernel(
    x_ptr, bias_ptr, out_ptr,
    out_channels, out_width,
    BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    oc = tl.program_id(1)

    w_off = tl.arange(0, BLOCK_W)
    w_mask = w_off < out_width

    x_vals = tl.load(x_ptr + b * out_channels * out_width + oc * out_width + w_off,
                     mask=w_mask, other=0.0)
    bias_val = tl.load(bias_ptr + oc)
    result = x_vals + bias_val

    tl.store(out_ptr + b * out_channels * out_width + oc * out_width + w_off,
             result, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        # Step 1: Softplus in Triton
        x_sp = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 1024
        grid_sp = ((numel + BLOCK - 1) // BLOCK,)
        _softplus_kernel[grid_sp](x, x_sp, numel, BLOCK=BLOCK)

        # Step 2: Conv1d using PyTorch (matches NPU reference exactly)
        x_conv = F.conv1d(x_sp, self.conv1d.weight, self.conv1d.bias, stride=1, padding=0)

        # Step 3: Add bias in Triton
        batch_size = x_conv.shape[0]
        out_width = x_conv.shape[2]
        out = torch.empty_like(x_conv)

        BLOCK_W = 256
        grid_bias = (batch_size, self.out_channels)

        _add_bias_kernel[grid_bias](
            x_conv, self.bias, out,
            self.out_channels, out_width,
            BLOCK_W=BLOCK_W,
        )
        return out
