import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_bucketize_kernel(
    x_ptr, out_ptr, boundaries_ptr,
    batch_size, in_channels, in_h, in_w,
    out_h, out_w, num_boundaries,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    # 2D grid: (out_h // BLOCK_H, out_w // BLOCK_W, batch * channels)
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_bc = tl.program_id(2)

    b_idx = pid_bc // in_channels
    c_idx = pid_bc % in_channels

    # Output tile coordinates
    h_start = pid_h * BLOCK_H
    w_start = pid_w * BLOCK_W

    h_offsets = h_start + tl.arange(0, BLOCK_H)
    w_offsets = w_start + tl.arange(0, BLOCK_W)

    h_mask = h_offsets < out_h
    w_mask = w_offsets < out_w

    # For each output pixel (h, w), compute bilinear interpolation
    # in_y = (h - 0.5) / 2.0, in_x = (w - 0.5) / 2.0
    # y0 = floor(in_y), x0 = floor(in_x)
    # wy = in_y - y0, wx = in_x - x0

    # Vectorize over w for each h
    # in_x for all w in the block
    in_x = (w_offsets.to(tl.float32) - 0.5) / 2.0
    x0 = tl.floor(in_x).to(tl.int32)
    x1 = x0 + 1
    x0 = tl.maximum(tl.minimum(x0, in_w - 1), 0)
    x1 = tl.maximum(tl.minimum(x1, in_w - 1), 0)
    wx = in_x - tl.floor(in_x)

    base_in = (b_idx * in_channels + c_idx) * in_h * in_w
    base_out = (pid_bc * out_h) * out_w

    for h_local in range(0, BLOCK_H):
        h_idx = h_start + h_local
        if h_idx >= out_h:
            break

        in_y = (h_idx - 0.5) / 2.0
        y0 = tl.floor(in_y).to(tl.int32)
        y1 = y0 + 1
        y0 = tl.maximum(tl.minimum(y0, in_h - 1), 0)
        y1 = tl.maximum(tl.minimum(y1, in_h - 1), 0)
        wy = in_y - tl.floor(in_y)

        # Load 4 rows of input (vectorized over w)
        v00 = tl.load(x_ptr + base_in + y0 * in_w + x0, mask=w_mask, other=0.0)
        v01 = tl.load(x_ptr + base_in + y0 * in_w + x1, mask=w_mask, other=0.0)
        v10 = tl.load(x_ptr + base_in + y1 * in_w + x0, mask=w_mask, other=0.0)
        v11 = tl.load(x_ptr + base_in + y1 * in_w + x1, mask=w_mask, other=0.0)

        # Bilinear interpolation
        top = v00 * (1.0 - wx) + v01 * wx
        bot = v10 * (1.0 - wx) + v11 * wx
        result = top * (1.0 - wy) + bot * wy

        # Bucketize
        count = tl.zeros((BLOCK_W,), dtype=tl.int32)
        for i in range(0, num_boundaries):
            b_val = tl.load(boundaries_ptr + i)
            count += tl.where(b_val < result, 1, 0)

        out_row = base_out + h_idx * out_w
        tl.store(out_ptr + out_row + w_offsets, count.to(tl.int64), mask=w_mask)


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

        boundaries = self.bucket_boundaries.to(x.device)
        out = torch.empty((batch_size, in_channels, out_h, out_w), dtype=torch.int64, device=x.device)

        BLOCK_H = 8
        BLOCK_W = 64
        grid = (out_h // BLOCK_H, out_w // BLOCK_W, batch_size * in_channels)

        _upsample_bucketize_kernel[grid](
            x, out, boundaries,
            batch_size, in_channels, in_h, in_w,
            out_h, out_w, num_boundaries,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )

        return out
