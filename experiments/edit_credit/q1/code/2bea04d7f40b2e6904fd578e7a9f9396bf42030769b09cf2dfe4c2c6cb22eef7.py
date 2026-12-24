import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_unpool1d_kernel(x, indices, output,
                         batch_size, num_channels, input_width, output_width):
    b = tl.program_id(0)
    c = tl.program_id(1)
    # zero out this (b, c) row of output
    out_row_ptr = output + ((b * num_channels + c) * output_width)
    for off in range(0, output_width):
        tl.store(out_row_ptr + off, 0)
    # scatter x[b, c, i] to output[b, c, indices[b, c, i]]
    base = (b * num_channels + c) * input_width
    for i in range(input_width):
        idx = tl.load(indices + base + i)
        val = tl.load(x + base + i)
        tl.store(output + ((b * num_channels + c) * output_width) + idx, val)


class ModelNew(nn.Module):
    def __init__(self, num_channels, kernel_size, stride, padding, output_size):
        super().__init__()
        self.num_channels = num_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_size = output_size

    def forward(self, x, indices):
        batch_size, num_channels, input_width = x.shape
        output_width = self.output_size[2] if isinstance(self.output_size, (tuple, list)) else self.output_size
        output = torch.empty((batch_size, num_channels, output_width), device=x.device, dtype=x.dtype)
        _max_unpool1d_kernel[(batch_size, num_channels)](
            x, indices, output,
            batch_size, num_channels, input_width, output_width,
        )
        return output
