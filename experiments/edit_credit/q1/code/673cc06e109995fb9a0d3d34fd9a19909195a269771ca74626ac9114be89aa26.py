import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(x, indices, out,
                        batch_size, channels, height, width,
                        num_features, out_h, out_w,
                        BLOCK_W: tl.constexpr):
    # Each program handles one (batch, channel, out_row) tile
    # out_h output rows, each covering a slice of the width dim
    b = tl.program_id(0)
    c = tl.program_id(1)
    oh = tl.program_id(2)

    # Input is (batch, channels, height, width)
    # gather on dim=2 (height): result[b, c, f, w] = x[b, c, indices[b,c,f,w], w]
    # After gather: shape (batch, channels, num_features, width)
    # Then AdaptiveAvgPool2d to (out_h, out_w)
    # pool input: (batch, channels, num_features, width) -> (batch, channels, out_h, out_w)
    # pool kernel: for output (oh, ow), average over input rows [oh*num_features//out_h : (oh+1)*num_features//out_h]
    # and cols [ow*width//out_w : (ow+1)*width//out_w]

    # Compute input row range for this output row
    in_row_start = oh * num_features // out_h
    in_row_end = (oh + 1) * num_features // out_h

    # For each output col, compute the sum over the in_row range and col range
    # out_w output cols, each covering width//out_w cols of input
    col_start = 0
    for ow in range(out_w):
        col_begin = ow * width // out_w
        col_end = (ow + 1) * width // out_w
        col_count = col_end - col_begin

        total = tl.zeros((1,), dtype=tl.float32)
        for r in range(in_row_start, in_row_end):
            # Load indices[b, c, r, col_begin:col_end]
            # and x[b, c, indices, col_begin:col_end]
            col_offsets = col_begin + tl.arange(0, BLOCK_W)
            col_mask = col_offsets < col_end
            idx = tl.load(indices + (b * channels + c) * num_features * width
                          + r * width + col_offsets, mask=col_mask, other=0)
            # x[b, c, idx, col_offsets]
            vals = tl.load(x + (b * channels + c) * height * width
                           + idx * width + col_offsets, mask=col_mask, other=0.0)
            total += tl.sum(vals)

        out_val = total / (in_row_end - in_row_start) / col_count
        # out shape: (batch, channels, out_h, out_w)
        tl.store(out + (b * channels + c) * out_h * out_w + oh * out_w + ow, out_val)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = pool_output_size

    def forward(self, x, indices):
        batch_size, channels, height, width = x.shape
        out_h, out_w = self.pool_output_size
        out = torch.empty((batch_size, channels, out_h, out_w), device=x.device, dtype=x.dtype)

        BLOCK_W = 64
        grid = (batch_size, channels, out_h)
        _gather_pool_kernel[grid](
            x, indices, out,
            batch_size, channels, height, width,
            self.num_features, out_h, out_w,
            BLOCK_W=BLOCK_W,
        )
        return out
