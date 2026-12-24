import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(x_ptr, out_ptr,
                           batch_size, in_channels, sequence_length,
                           kernel_size, stride, padding, dilation,
                           BLOCK_SEQ: tl.constexpr):
    # Each program handles one (batch, channel) pair
    bc = tl.program_id(0)
    b = bc // in_channels
    c = bc % in_channels

    # Output length: floor((sequence_length + 2*padding - dilation*(kernel_size-1) - 1) / stride) + 1
    out_len = (sequence_length + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1

    # For each output position, compute max over the kernel window
    # Output position o maps to input start: o * stride - padding
    # Window covers input indices: [o*stride - padding, o*stride - padding + dilation*(kernel_size-1)]
    o = tl.program_id(1)

    # Input start index for this output position
    input_start = o * stride - padding

    # Load the kernel window and compute sqrt then max
    # Window indices: input_start + i * dilation for i in [0, kernel_size)
    max_val = -float('inf')
    for i in range(kernel_size):
        idx = input_start + i * dilation
        # Bounds check: input index must be in [0, sequence_length)
        if 0 <= idx < sequence_length:
            val = tl.load(x_ptr + b * in_channels * sequence_length +
                          c * sequence_length + idx)
            val = tl.sqrt(tl.maximum(val, 0.0))
            max_val = tl.maximum(max_val, val)

    # Store result
    out_offset = (b * in_channels + c) * out_len + o
    tl.store(out_ptr + out_offset, max_val)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        x = x.contiguous()
        batch_size, in_channels, sequence_length = x.shape

        out_len = (sequence_length + 2 * self.padding -
                   self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1

        out = torch.empty((batch_size, in_channels, out_len),
                          device=x.device, dtype=x.dtype)

        grid = (batch_size * in_channels, out_len)
        _sqrt_maxpool1d_kernel[grid](
            x, out,
            batch_size, in_channels, sequence_length,
            self.kernel_size, self.stride, self.padding, self.dilation,
            BLOCK_SEQ=1,
        )
        return out
