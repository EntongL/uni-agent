import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(x, indices, out,
                        channels, height, width,
                        num_features, out_h, out_w,
                        BLOCK_W: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    oh = tl.program_id(2)

    in_row_start = oh * num_features // out_h
    in_row_end = (oh + 1) * num_features // out_h

    for ow in range(out_w):
        col_begin = ow * width // out_w
        col_end = (ow + 1) * width // out_w
        col_count = col_end - col_begin

        total = tl.zeros((BLOCK_W,), dtype=tl.float32)
        for r in range(in_row_start, in_row_end):
            col_offsets = col_begin + tl.arange(0, BLOCK_W)
            col_mask = col_offsets < col_end
            idx = tl.load(indices + (b * channels + c) * num_features * width
                          + r * width + col_offsets, mask=col_mask, other=0)
            vals = tl.load(x + (b * channels + c) * height * width
                           + idx * width + col_offsets, mask=col_mask, other=0.0)
            total += vals

        out_val = tl.sum(total) / (in_row_end - in_row_start) / col_count
        tl.store(out + (b * channels + c) * out_h * out_w + oh * out_w + ow,
                 out_val)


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

        BLOCK_W = 32
        grid = (batch_size, channels, out_h)
        _gather_pool_kernel[grid](
            x, indices, out,
            channels, height, width,
            self.num_features, out_h, out_w,
            BLOCK_W=BLOCK_W,
        )
        return out
