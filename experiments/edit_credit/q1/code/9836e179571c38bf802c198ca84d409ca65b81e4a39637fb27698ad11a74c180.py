import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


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
        self.softplus = nn.Softplus()

    def forward(self, x):
        x = self.softplus(x)
        x = F.conv1d(x, self.conv1d.weight, self.conv1d.bias, stride=1, padding=0)

        batch_size = x.shape[0]
        out_width = x.shape[2]
        out = torch.empty_like(x)

        BLOCK_W = 256
        grid = (batch_size, self.out_channels)

        _add_bias_kernel[grid](
            x, self.bias, out,
            self.out_channels, out_width,
            BLOCK_W=BLOCK_W,
        )
        return out
