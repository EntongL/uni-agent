import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_avgpool1d_kernel(x, out,
                           batch_size, in_channels, length,
                           kernel_size, stride, padding,
                           out_length):
    batch = tl.program_id(0)
    channel = tl.program_id(1)
    out_pos = tl.program_id(2)

    # starting position in the padded input for this output position
    start = out_pos * stride - padding

    base = x + (batch * in_channels + channel) * length
    total = tl.zeros((kernel_size,), dtype=x.dtype.element_ty)
    for k in tl.range(kernel_size):
        pos = start + k
        valid = (pos >= 0) & (pos < length)
        val = tl.load(base + pos, mask=valid, other=0.0)
        total += tl.sign(val)

    avg = total / kernel_size
    out_ptr = out + (batch * in_channels + channel) * out_length + out_pos
    tl.store(out_ptr, avg)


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
        _sign_avgpool1d_kernel[(batch_size, in_channels, out_length)](
            x, out,
            batch_size, in_channels, length,
            self.kernel_size, self.stride, self.padding,
            out_length,
        )
        return out
