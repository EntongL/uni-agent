import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, dim1_size, dim2_size, dim3_size):
    # Each program handles one (batch, channel) slice
    # x shape: [64, 128, 512, 1024], reduce along dim=1 (size 128)
    # out shape: [64, 1, 512, 1024]
    pid = tl.program_id(0)
    # Total output elements per (batch, channel) = dim2_size * dim3_size
    # We'll process one output element per program step
    # Total programs = 64 * 128 = 8192, but we use a fixed grid approach

    # Actually, let's use a 2D grid: pid0 for batch*channel, pid1 for tile in dim2*dim3
    # Simpler: each program handles one (batch, channel) pair and loops over dim2*dim3
    batch_idx = pid // dim1_size  # 0..63
    channel_idx = pid % dim1_size  # 0..127

    # For each output position in [dim2_size, dim3_size], compute max over dim1
    # Loop over dim2*dim3 in tiles
    total_out = dim2_size * dim3_size
    tile_size = 256

    for offset in range(0, total_out, tile_size):
        out_idx = offset + tl.arange(0, tile_size)
        mask = out_idx < total_out
        d2_idx = out_idx // dim3_size
        d3_idx = out_idx % dim3_size

        # Load x[batch_idx, :, d2_idx, d3_idx] for all channel values
        # x is [64, 128, 512, 1024], so x[batch, channel, d2, d3]
        # stride for batch = dim1_size * dim2_size * dim3_size
        # stride for channel = dim2_size * dim3_size
        # stride for d2 = dim3_size
        # stride for d3 = 1
        batch_stride = dim1_size * dim2_size * dim3_size
        channel_stride = dim2_size * dim3_size

        # Load all values along dim1 for this (batch, d2, d3) position
        # x[batch_idx, channel, d2_idx, d3_idx] for channel in 0..dim1_size-1
        vals = tl.load(
            x_ptr + batch_idx * batch_stride
            + tl.arange(0, dim1_size) * channel_stride
            + d2_idx * dim3_size
            + d3_idx,
            mask=mask, other=float('-inf')
        )
        # vals shape: [dim1_size, tile_size]
        result = tl.max(vals, axis=0)
        result = tl.log2(result)

        # Store to out[batch_idx, 0, d2_idx, d3_idx]
        # out shape: [64, 1, 512, 1024]
        out_batch_stride = dim2_size * dim3_size
        tl.store(
            out_ptr + batch_idx * out_batch_stride + d2_idx * dim3_size + d3_idx,
            result,
            mask=mask
        )


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        dim1_size = shape[1]
        dim2_size = shape[2]
        dim3_size = shape[3]
        out = torch.empty((shape[0], 1, dim2_size, dim3_size), device=x.device, dtype=x.dtype)
        grid = (shape[0] * dim1_size,)
        _max_log2_kernel[grid](x, out, dim1_size, dim2_size, dim3_size)
        return out
