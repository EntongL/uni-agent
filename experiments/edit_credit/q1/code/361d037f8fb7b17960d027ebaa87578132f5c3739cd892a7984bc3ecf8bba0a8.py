import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(x_ptr, out_ptr, seq_len,
                           kernel_size, stride, padding, dilation,
                           BLOCK: tl.constexpr):
    # Each program handles one (batch, channel) output row
    bc = tl.program_id(0)
    batch = bc // 16  # in_channels = 16
    channel = bc % 16

    # Output length: floor((seq_len + 2*padding - dilation*(kernel_size-1) - 1) / stride) + 1
    out_len = (seq_len + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1

    # Load the full input row (with padding) and compute sqrt
    # Input position for output index o: o * stride - padding + i * dilation
    # We process output in tiles of BLOCK
    for o_start in range(0, out_len, BLOCK):
        o_idx = o_start + tl.arange(0, BLOCK)
        o_mask = o_idx < out_len

        # For each output position, compute max over kernel
        # Input positions: o*stride - padding + i*dilation for i in [0, kernel_size)
        # We load the input values for all kernel positions
        # max_val = max over i of sqrt(x[batch, channel, o*stride - padding + i*dilation])
        max_val = tl.full([BLOCK], float('-inf'), dtype=tl.float32)
        for i in range(kernel_size):
            in_pos = o_idx * stride - padding + i * dilation
            in_mask = o_mask & (in_pos >= 0) & (in_pos < seq_len)
            vals = tl.load(x_ptr + (batch * 16 + channel) * seq_len + in_pos,
                           mask=in_mask, other=float('-inf'))
            sqrt_vals = tl.sqrt(tl.maximum(vals, 0))
            max_val = tl.maximum(max_val, sqrt_vals)

        tl.store(out_ptr + bc * out_len + o_idx, max_val, mask=o_mask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        x = x.contiguous()
        batch_size, in_channels, seq_len = x.shape
        out_len = (seq_len + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        out = torch.empty((batch_size, in_channels, out_len), device=x.device, dtype=x.dtype)
        grid = (batch_size * in_channels,)
        _sqrt_maxpool1d_kernel[grid](
            x, out, seq_len,
            self.kernel_size, self.stride, self.padding, self.dilation,
            BLOCK=64,
        )
        return out
