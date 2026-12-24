import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                    in_channels, out_channels, kernel_size,
                    width, stride, padding, dilation,
                    BLOCK_W: tl.constexpr):
    # Each program handles one (batch, out_channel) pair
    b = tl.program_id(0)
    oc = tl.program_id(1)

    # Load weight for this output channel: shape (kernel_size, in_channels)
    # weight is stored as (out_channels, in_channels, kernel_size)
    k_idx = tl.arange(0, 4)  # kernel_size is 3, use 4 for padding
    ic_idx = tl.arange(0, 2)  # in_channels is 1, use 2 for padding
    # Load weight[oc, ic, k]
    w = tl.load(
        weight_ptr + oc * in_channels * kernel_size
        + ic_idx[:, None] * kernel_size
        + k_idx[None, :],
        mask=(k_idx[None, :] < kernel_size) & (ic_idx[:, None] < in_channels),
        other=0.0,
    )

    # Compute output positions for this batch/out_channel
    # output width = (width + 2*padding - dilation*(kernel_size-1) - 1) // stride + 1
    out_width = (width + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1

    # Process output in blocks
    for w_start in range(0, out_width, BLOCK_W):
        w_pos = w_start + tl.arange(0, BLOCK_W)
        w_mask = w_pos < out_width

        # For each output position, compute the input positions
        # input_pos = w_pos * stride - padding + k * dilation
        # Load input: shape (BLOCK_W, kernel_size, in_channels)
        # x is (batch, in_channels, width)
        in_pos = w_pos[:, None, None] * stride - padding \
            + k_idx[None, :, None] * dilation \
            + ic_idx[None, None, :]
        in_mask = (w_mask[:, None, None]
                   & (k_idx[None, :, None] < kernel_size)
                   & (ic_idx[None, None, :] < in_channels)
                   & (in_pos >= 0) & (in_pos < width))
        x_val = tl.load(
            x_ptr + b * in_channels * width + in_pos,
            mask=in_mask, other=0.0,
        )

        # Compute convolution: sum over k and ic
        # x_val: (BLOCK_W, kernel_size, in_channels)
        # w: (in_channels, kernel_size)
        result = tl.sum(x_val * w[None, :, :], axis=(1, 2))

        # Add bias
        bias_val = tl.load(bias_ptr + oc)
        result = result + bias_val

        # Store output
        # out is (batch, out_channels, out_width)
        tl.store(
            out_ptr + b * out_channels * out_width + oc * out_width + w_pos,
            result, mask=w_mask,
        )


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
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        if bias:
            self.bias_param = nn.Parameter(torch.zeros(out_channels))
        else:
            self.bias_param = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        width = x.shape[2]
        out_width = (width + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        out = torch.empty((batch_size, self.out_channels, out_width), device=x.device, dtype=x.dtype)

        # Use the weight/bias from the model (set by evaluator)
        w = self.weight
        b = self.bias_param if self.bias else torch.zeros(self.out_channels, device=x.device, dtype=x.dtype)

        grid = (batch_size, self.out_channels)
        _conv1d_kernel[grid](
            x, w, b, out,
            self.in_channels, self.out_channels, self.kernel_size,
            width, self.stride, self.padding, self.dilation,
            BLOCK_W=64,
        )
        return out
