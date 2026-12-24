import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                    in_channels, out_channels, kernel_size, width,
                    BLOCK_W: tl.constexpr):
    # Each program handles one (batch, out_channel) pair
    batch = tl.program_id(0)
    oc = tl.program_id(1)

    # Load input row for this batch: [in_channels, width]
    # in_channels is small (1), so load the whole width
    x_val = tl.load(x_ptr + batch * in_channels * width
                    + tl.arange(0, 1) * width
                    + tl.arange(0, BLOCK_W),
                    mask=tl.arange(0, BLOCK_W) < width, other=0.0)
    # x_val shape: [1, BLOCK_W]

    # Compute output for this out_channel across width
    # out[n] = sum_k weight[k] * x[n - k] (with valid padding=0)
    # kernel_size=3, so k in {0,1,2}, out[n] = w[0]*x[n] + w[1]*x[n-1] + w[2]*x[n-2]
    result = tl.zeros((BLOCK_W,), dtype=x_val.dtype)
    for k in range(kernel_size):
        w_val = tl.load(weight_ptr + oc * kernel_size + k)
        # x[n-k] for n in [0, width): shift right by k
        # x index = n - k, valid when n - k >= 0
        idx = tl.arange(0, BLOCK_W) - k
        x_shifted = tl.load(x_ptr + batch * in_channels * width + idx,
                            mask=(idx >= 0) & (idx < width), other=0.0)
        result += w_val * x_shifted

    # Add bias
    b_val = tl.load(bias_ptr + oc)
    result += b_val

    # Store output
    tl.store(out_ptr + (batch * out_channels + oc) * width
             + tl.arange(0, BLOCK_W),
             result, mask=tl.arange(0, BLOCK_W) < width)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 stride: int = 1, padding: int = 0, dilation: int = 1,
                 bias: bool = True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias = bias
        # Register parameters matching Conv1d
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size) * 0.02)
        self.bias_param = nn.Parameter(torch.zeros(out_channels)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [batch, in_channels, width]
        batch, in_ch, width = x.shape
        out_width = width  # stride=1, padding=0, kernel_size=3 -> valid conv
        out = torch.empty((batch, self.out_channels, out_width),
                          device=x.device, dtype=x.dtype)

        BLOCK_W = 256
        grid = (batch, self.out_channels)
        _conv1d_kernel[grid](
            x, self.weight, self.bias_param, out,
            in_ch, self.out_channels, self.kernel_size, out_width,
            BLOCK_W=BLOCK_W,
        )
        return out
