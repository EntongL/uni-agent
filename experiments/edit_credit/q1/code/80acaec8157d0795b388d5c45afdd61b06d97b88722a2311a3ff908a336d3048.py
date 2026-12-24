import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(x_ptr, out_ptr,
                            batch_size, in_channels, sequence_length,
                            kernel_size, stride, padding, dilation,
                            BLOCK_LEN: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    out_len = (sequence_length + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1

    x_base = x_ptr + (b * in_channels + c) * sequence_length

    for out_start in range(0, out_len, BLOCK_LEN):
        out_idx = out_start + tl.arange(0, BLOCK_LEN)
        out_mask = out_idx < out_len
        # For each output position, compute max over the kernel window
        # input position for output i: i * stride - padding + k * dilation
        # We need max over k in [0, kernel_size)
        # Load the input window: for each out_idx, the input range is
        # [out_idx * stride - padding, out_idx * stride - padding + (kernel_size-1)*dilation]
        in_start = out_idx * stride - padding
        # Load a block of inputs covering the full window
        # Max window size = (kernel_size - 1) * dilation + 1
        window_size = (kernel_size - 1) * dilation + 1
        # Load inputs for all output positions in this block
        # in_idx ranges from in_start to in_start + window_size - 1
        in_offsets = tl.arange(0, BLOCK_LEN + window_size)
        # For each output position o, input positions are [o*stride - padding, o*stride - padding + window_size - 1]
        # We load a 2D block: [BLOCK_LEN, window_size_padded]
        # But simpler: just load the full input range and compute max via sliding
        # Actually, let's just do it directly: for each output, load kernel_size values
        # Since kernel_size is small (3), we can unroll

        # General approach: load the input segment needed
        # min in_idx = 0 * stride - padding = -padding
        # max in_idx = (out_len-1) * stride - padding + (kernel_size-1)*dilation
        # Load with bounds checking

        # For each output position, compute the max of kernel_size input values
        # in_pos(k) = out_idx * stride - padding + k * dilation
        result = tl.full([BLOCK_LEN], float('-inf'), dtype=tl.float32)
        for k in range(kernel_size):
            in_pos = in_start + k * dilation
            in_mask = out_mask & (in_pos >= 0) & (in_pos < sequence_length)
            val = tl.load(x_base + in_pos, mask=in_mask, other=float('-inf'))
            val = tl.sqrt(val)
            result = tl.maximum(result, val)

        tl.store(out_ptr + (b * in_channels + c) * out_len + out_idx,
                 result, mask=out_mask)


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
        out_len = (sequence_length + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        out = torch.empty((batch_size, in_channels, out_len), device=x.device, dtype=x.dtype)

        BLOCK_LEN = 32
        grid = (batch_size, in_channels)
        _sqrt_maxpool1d_kernel[grid](
            x, out,
            batch_size, in_channels, sequence_length,
            self.kernel_size, self.stride, self.padding, self.dilation,
            BLOCK_LEN=BLOCK_LEN,
        )
        return out
