import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avg_pool1d_stack_kernel(
    x_ptr, out_ptr,
    batch_size, in_channels, width, output_size,
    BLOCK_W: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
):
    # Each program handles one (batch, channel) pair
    pid = tl.program_id(0)
    b = pid // in_channels
    c = pid % in_channels

    # Input pointer for this (batch, channel)
    x_offset = b * in_channels * width + c * width

    # Process output positions in blocks
    for j_start in range(0, output_size, BLOCK_W):
        j_indices = j_start + tl.arange(0, BLOCK_W)
        mask = j_indices < output_size

        # Compute input start for each output position
        in_start = j_indices * width // output_size

        # Load the chunk of inputs for each output position
        # Shape: (BLOCK_W, CHUNK_SIZE)
        input_indices = in_start[:, None] + tl.arange(0, CHUNK_SIZE)[None, :]
        input_mask = mask[:, None]
        vals = tl.load(x_ptr + x_offset + input_indices, mask=input_mask, other=0.0)
        result = tl.sum(vals, axis=1) / CHUNK_SIZE

        # Store to both stack positions: out[0, b, c, j] and out[1, b, c, j]
        # out shape: (2, batch_size, in_channels, output_size)
        out_offset_0 = b * in_channels * output_size + c * output_size
        out_offset_1 = batch_size * in_channels * output_size + b * in_channels * output_size + c * output_size

        tl.store(out_ptr + out_offset_0 + j_indices, result, mask=mask)
        tl.store(out_ptr + out_offset_1 + j_indices, result, mask=mask)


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
        chunk_size = width // output_size

        out = torch.empty((2, batch_size, in_channels, output_size), device=x.device, dtype=x.dtype)

        grid = (batch_size * in_channels,)
        _adaptive_avg_pool1d_stack_kernel[grid](
            x, out,
            batch_size, in_channels, width, output_size,
            BLOCK_W=16,
            CHUNK_SIZE=chunk_size,
        )
        return out
