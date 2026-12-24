import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avg_pool1d_stack_kernel(
    x_ptr, out_ptr,
    batch_size, in_channels, width, output_size,
    BLOCK_W: tl.constexpr,
):
    # Each program handles one (batch, channel, output_index)
    b = tl.program_id(0)
    c = tl.program_id(1)
    o = tl.program_id(2)

    # Compute input range for this output bin
    # AdaptiveAvgPool1d: output_size bins over width
    # bin i covers [i * width // output_size, (i+1) * width // output_size)
    start = o * width // output_size
    end = (o + 1) * width // output_size
    length = end - start

    # Load the slice and compute mean
    total = tl.zeros((), dtype=tl.float32)
    for offset in range(0, length, BLOCK_W):
        idx = offset + tl.arange(0, BLOCK_W)
        mask = idx < length
        vals = tl.load(x_ptr + (b * in_channels + c) * width + start + idx,
                       mask=mask, other=0.0)
        total += tl.sum(vals)

    mean = total / length

    # Write to both stack positions: out[0, b, c, o] and out[1, b, c, o]
    # out shape: (2, batch_size, in_channels, output_size)
    out_offset = (b * in_channels + c) * output_size + o
    tl.store(out_ptr + out_offset, mean)
    tl.store(out_ptr + batch_size * in_channels * output_size + out_offset, mean)


class ModelNew(nn.Module):
    def __init__(self, in_channels, output_size):
        super().__init__()
        self.in_channels = in_channels
        self.output_size = output_size

    def forward(self, x):
        batch_size = x.shape[0]
        in_channels = x.shape[1]
        width = x.shape[2]
        output_size = self.output_size

        out = torch.empty((2, batch_size, in_channels, output_size),
                          device=x.device, dtype=x.dtype)

        grid = (batch_size, in_channels, output_size)
        _adaptive_avg_pool1d_stack_kernel[grid](
            x, out,
            batch_size, in_channels, width, output_size,
            BLOCK_W=32,
        )
        return out
