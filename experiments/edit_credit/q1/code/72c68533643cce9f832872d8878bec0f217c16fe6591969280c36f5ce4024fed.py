import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_avgpool1d_kernel(
    x_ptr, out_ptr,
    batch, channels, length,
    kernel_size, stride, padding,
    out_length,
    BLOCK_L: tl.constexpr,
):
    pid = tl.program_id(0)
    # each program handles one (batch, channel) row
    row = pid
    b = row // channels
    c = row % channels

    row_start = b * channels * length + c * length

    # output length = (length + 2*padding - kernel_size) // stride + 1
    for o in range(0, out_length, BLOCK_L):
        offs = o + tl.arange(0, BLOCK_L)
        mask = offs < out_length
        # input position for each output
        in_pos = o + tl.arange(0, BLOCK_L) * stride - padding
        # gather kernel_size taps
        acc = tl.zeros((BLOCK_L,), dtype=tl.float32)
        for k in range(kernel_size):
            idx = in_pos + k
            m = mask & (idx >= 0) & (idx < length)
            vals = tl.load(x_ptr + row_start + idx, mask=m, other=0.0)
            vals = tl.where(vals > 0, 1.0, tl.where(vals < 0, -1.0, 0.0))
            acc += vals
        result = acc / kernel_size
        tl.store(out_ptr + row * out_length + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.in_channels = in_channels

    def forward(self, x):
        batch, channels, length = x.shape
        out_length = (length + 2 * self.padding - self.kernel_size) // self.stride + 1
        out = torch.empty((batch, channels, out_length), device=x.device, dtype=x.dtype)
        grid = (batch * channels,)
        _sign_avgpool1d_kernel[grid](
            x, out,
            batch, channels, length,
            self.kernel_size, self.stride, self.padding,
            out_length,
            BLOCK_L=32,
        )
        return out
