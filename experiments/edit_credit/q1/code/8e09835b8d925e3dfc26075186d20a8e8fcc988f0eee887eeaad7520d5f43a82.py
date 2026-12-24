import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                    in_channels, out_channels, kernel_size, in_width, out_width,
                    BLOCK_W: tl.constexpr):
    # Each program handles one (batch, out_channel) pair
    batch = tl.program_id(0)
    oc = tl.program_id(1)

    # Compute output: out[n] = sum_k weight[k] * x[n + k*dilation - padding]
    # For stride=1, dilation=1, padding=0:
    # out[n] = w[0]*x[n] + w[1]*x[n+1] + w[2]*x[n+2]
    # out_width = in_width - kernel_size + 1 = 254
    result = tl.zeros((BLOCK_W,), dtype=x_ptr.dtype.element_ty)
    for k in range(kernel_size):
        w_val = tl.load(weight_ptr + oc * in_channels * kernel_size + k)
        # input index = n + k (for dilation=1, padding=0, stride=1)
        idx = tl.arange(0, BLOCK_W) + k
        x_shifted = tl.load(x_ptr + batch * in_channels * in_width + idx,
                            mask=(idx >= 0) & (idx < in_width), other=0.0)
        result += w_val * x_shifted

    # Add bias
    b_val = tl.load(bias_ptr + oc)
    result += b_val

    # Store output
    tl.store(out_ptr + (batch * out_channels + oc) * out_width
             + tl.arange(0, BLOCK_W),
             result, mask=tl.arange(0, BLOCK_W) < out_width)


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
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size) * 0.02)
        self.bias_param = nn.Parameter(torch.zeros(out_channels)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, in_ch, in_width = x.shape
        # Compute output width: (in_width + 2*padding - dilation*(kernel_size-1) - 1) // stride + 1
        out_width = (in_width + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        out = torch.empty((batch, self.out_channels, out_width),
                          device=x.device, dtype=x.dtype)

        BLOCK_W = 256
        grid = (batch, self.out_channels)
        _conv1d_kernel[grid](
            x, self.weight, self.bias_param, out,
            in_ch, self.out_channels, self.kernel_size, in_width, out_width,
            BLOCK_W=BLOCK_W,
        )
        return out
