import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_avgpool1d_kernel(x, out,
                           batch_size, in_channels, length, out_length,
                           kernel_size, stride, padding,
                           BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)  # batch * in_channels + channel
    # each program handles one (batch, channel) row, loops over output positions
    # compute base pointer for this row
    x_row = x + row * length
    out_row = out + row * out_length

    # accumulate over output positions in blocks
    for out_start in range(0, out_length, BLOCK_SIZE):
        out_offsets = out_start + tl.arange(0, BLOCK_SIZE)
        out_mask = out_offsets < out_length
        # input position for each output: in_pos = out_pos * stride - padding
        in_center = out_offsets * stride - padding
        # sum over kernel window
        acc = tl.zeros((BLOCK_SIZE,), dtype=x.dtype.element_ty)
        for k in tl.static_range(kernel_size):
            pos = in_center + k
            mask = out_mask & (pos >= 0) & (pos < length)
            val = tl.load(x_row + pos, mask=mask, other=0.0)
            val = tl.sign(val)
            acc += val
        acc = acc / kernel_size
        tl.store(out_row + out_offsets, acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        batch_size, in_channels, length = x.shape
        out_length = (length + 2 * self.padding - self.kernel_size) // self.stride + 1
        out = torch.empty((batch_size, in_channels, out_length), device=x.device, dtype=x.dtype)
        row_count = batch_size * in_channels
        BLOCK_SIZE = 16
        _sign_avgpool1d_kernel[(row_count,)](
            x, out,
            batch_size, in_channels, length, out_length,
            self.kernel_size, self.stride, self.padding,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
