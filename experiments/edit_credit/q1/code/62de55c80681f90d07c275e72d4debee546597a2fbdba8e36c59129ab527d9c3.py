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

    # Input base pointer for this (batch, channel)
    # x is (batch_size, in_channels, sequence_length)
    x_base = x_ptr + (b * in_channels + c) * sequence_length

    # Output base pointer
    # out is (batch_size, in_channels, out_len)
    out_base = out_ptr + (b * in_channels + c) * out_len

    # Process output positions in blocks
    for out_start in range(0, out_len, BLOCK_SEQ):
        out_offsets = out_start + tl.arange(0, BLOCK_SEQ)
        out_mask = out_offsets < out_len

        # For each output position, we need to find the max over the kernel window
        # Input position for output i: start = i * stride - padding
        # Window covers: start + dilation * arange(0, kernel_size)
        # We compute the max over the kernel dimension

        # Gather input positions for this block of outputs
        # input_start for each output: out_offsets * stride - padding
        input_starts = out_offsets * stride - padding

        # For each kernel element k in [0, kernel_size):
        # input_pos = input_starts + dilation * k
        # We need max over k

        # Use a loop over kernel_size (small, typically 3)
        result = tl.full([BLOCK_SEQ], float('-inf'), dtype=tl.float32)
        for k in range(0, kernel_size):
            input_pos = input_starts + dilation * k
            # Mask: input_pos must be in [0, sequence_length)
            in_mask = (input_pos >= 0) & (input_pos < sequence_length) & out_mask
            # Load input values
            vals = tl.load(x_base + input_pos, mask=in_mask, other=float('-inf'))
            # Apply sqrt
            vals = tl.sqrt(vals)
            result = tl.maximum(result, vals)

        # Store output
        tl.store(out_base + out_offsets, result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        batch_size, in_channels, sequence_length = x.shape
        out_len = (sequence_length + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        out = torch.empty((batch_size, in_channels, out_len), device=x.device, dtype=x.dtype)

        BLOCK_SEQ = 64
        grid = (batch_size * in_channels,)

        _sqrt_maxpool1d_kernel[grid](
            x, out,
            batch_size, in_channels, sequence_length,
            self.kernel_size, self.stride, self.padding, self.dilation,
            BLOCK_SEQ=BLOCK_SEQ,
        )

        return out
