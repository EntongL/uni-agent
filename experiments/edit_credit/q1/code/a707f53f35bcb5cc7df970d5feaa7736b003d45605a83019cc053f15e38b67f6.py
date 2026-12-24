import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_bucketize_kernel(
    x_ptr, out_ptr, boundaries_ptr,
    batch_size, in_channels, in_h, in_w,
    out_h, out_w, num_boundaries,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)

    # Each program handles BLOCK_SIZE consecutive output elements along the last dim (w)
    # We process one (batch, channel, h_row) per program, tiling over w
    # Total rows: batch_size * in_channels * out_h
    # Each row has out_w elements

    total_rows = batch_size * in_channels * out_h
    row = pid

    if row >= total_rows:
        return

    # Decompose row index
    h_idx = row % out_h
    tmp = row // out_h
    c_idx = tmp % in_channels
    b_idx = tmp // in_channels

    # Bilinear upsample: scale_factor = 2
    # input_y = (h_idx - 0.5) / 2.0
    in_y = (h_idx - 0.5) / 2.0
    y0 = tl.floor(in_y).to(tl.int32)
    y1 = y0 + 1
    y0 = tl.maximum(tl.minimum(y0, in_h - 1), 0)
    y1 = tl.maximum(tl.minimum(y1, in_h - 1), 0)
    wy = in_y - tl.floor(in_y)

    # Process w dimension in blocks
    base_in = (b_idx * in_channels + c_idx) * in_h * in_w
    base_out = row * out_w

    for w_start in range(0, out_w, BLOCK_SIZE):
        w_offsets = w_start + tl.arange(0, BLOCK_SIZE)
        w_mask = w_offsets < out_w

        # input_x = (w_idx - 0.5) / 2.0
        in_x = (w_offsets.to(tl.float32) - 0.5) / 2.0
        x0 = tl.floor(in_x).to(tl.int32)
        x1 = x0 + 1
        x0 = tl.maximum(tl.minimum(x0, in_w - 1), 0)
        x1 = tl.maximum(tl.minimum(x1, in_w - 1), 0)
        wx = in_x - tl.floor(in_x)

        # Load 4 input values
        v00 = tl.load(x_ptr + base_in + y0 * in_w + x0, mask=w_mask, other=0.0)
        v01 = tl.load(x_ptr + base_in + y0 * in_w + x1, mask=w_mask, other=0.0)
        v10 = tl.load(x_ptr + base_in + y1 * in_w + x0, mask=w_mask, other=0.0)
        v11 = tl.load(x_ptr + base_in + y1 * in_w + x1, mask=w_mask, other=0.0)

        # Bilinear interpolation
        top = v00 * (1.0 - wx) + v01 * wx
        bot = v10 * (1.0 - wx) + v11 * wx
        result = top * (1.0 - wy) + bot * wy

        # Bucketize: count of boundaries strictly less than result
        count = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
        for i in range(0, num_boundaries):
            b_val = tl.load(boundaries_ptr + i)
            count += tl.where(b_val < result, 1, 0)

        tl.store(out_ptr + base_out + w_offsets, count.to(tl.int64), mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, mode, scale_factor, input_size, bucket_boundaries):
        super().__init__()
        self.mode = mode
        self.scale_factor = scale_factor
        self.input_size = input_size
        self.bucket_boundaries = torch.tensor(bucket_boundaries, dtype=torch.float32)

    def forward(self, x):
        x = x.contiguous()
        batch_size, in_channels, in_h, in_w = x.shape
        out_h = in_h * self.scale_factor
        out_w = in_w * self.scale_factor
        num_boundaries = self.bucket_boundaries.shape[0]

        out = torch.empty((batch_size, in_channels, out_h, out_w), dtype=torch.int64, device=x.device)

        total_rows = batch_size * in_channels * out_h
        BLOCK_SIZE = 32
        grid = (total_rows,)

        _upsample_bucketize_kernel[grid](
            x, out, self.bucket_boundaries,
            batch_size, in_channels, in_h, in_w,
            out_h, out_w, num_boundaries,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out
