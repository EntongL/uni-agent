import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(x_ptr, out_ptr,
                           batch_size, in_channels, seq_len,
                           kernel_size, stride, padding, dilation,
                           out_len,
                           BLOCK_K: tl.constexpr):
    # Each program handles one (batch, channel) pair
    bc = tl.program_id(0)
    b = bc // in_channels
    c = bc % in_channels

    # x is (batch, channels, seq_len)
    x_base = x_ptr + (b * in_channels + c) * seq_len
    # out is (batch, channels, out_len)
    out_base = out_ptr + (b * in_channels + c) * out_len

    for o_start in range(0, out_len, stride):
        # For each output position in this block
        for i in tl.range(0, stride):
            o = o_start + i
            if o < out_len:
                # Compute the input range for this output position
                # input_start = o * stride - padding
                input_start = o * stride - padding
                # Load kernel_size elements with dilation
                # positions: input_start + j * dilation for j in [0, kernel_size)
                offsets = tl.arange(0, BLOCK_K)
                # Actual input positions
                pos = input_start + offsets * dilation
                # Mask: valid if 0 <= pos < seq_len and offsets < kernel_size
                mask = (pos >= 0) & (pos < seq_len) & (offsets < kernel_size)
                # Load with sqrt
                vals = tl.load(x_base + pos, mask=mask, other=-float('inf'))
                vals = tl.sqrt(tl.maximum(vals, 0.0))
                result = tl.max(vals)
                tl.store(out_base + o, result)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        batch_size, in_channels, seq_len = x.shape
        out_len = (seq_len + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        out = torch.empty((batch_size, in_channels, out_len), device=x.device, dtype=x.dtype)

        grid = (batch_size * in_channels,)
        _sqrt_maxpool1d_kernel[grid](
            x, out,
            batch_size, in_channels, seq_len,
            self.kernel_size, self.stride, self.padding, self.dilation,
            out_len,
            BLOCK_K=16,
        )
        return out
