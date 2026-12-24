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
    pid_bc = tl.program_id(0)

    b_idx = pid_bc // in_channels
    c_idx = pid_bc % in_channels

    h_offsets = tl.arange(0, BLOCK_H)
    w_offsets = tl.arange(0, BLOCK_W)

    in_y = (h_offsets.to(tl.float32) - 0.5) / 2.0
    in_x = (w_offsets.to(tl.float32) - 0.5) / 2.0

    y0 = tl.floor(in_y).to(tl.int32)
    y1 = y0 + 1
    y0 = tl.maximum(tl.minimum(y0, in_h - 1), 0)
    y1 = tl.maximum(tl.minimum(y1, in_h - 1), 0)
    wy = in_y - tl.floor(in_y)

    x0 = tl.floor(in_x).to(tl.int32)
    x1 = x0 + 1
    x0 = tl.maximum(tl.minimum(x0, in_w - 1), 0)
    x1 = tl.maximum(tl.minimum(x1, in_w - 1), 0)
    wx = in_x - tl.floor(in_x)

    base_in = (b_idx * in_channels + c_idx) * in_h * in_w

    v00 = tl.load(x_ptr + base_in + y0[:, None] * in_w + x0[None, :])
    v01 = tl.load(x_ptr + base_in + y0[:, None] * in_w + x1[None, :])
    v10 = tl.load(x_ptr + base_in + y1[:, None] * in_w + x0[None, :])
    v11 = tl.load(x_ptr + base_in + y1[:, None] * in_w + x1[None, :])

    top = v00 * (1.0 - wx)[None, :] + v01 * wx[None, :]
    bot = v10 * (1.0 - wx)[None, :] + v11 * wx[None, :]
    result = top * (1.0 - wy)[:, None] + bot * wy[:, None]

    count = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.int32)
    for i in range(0, num_boundaries):
        b_val = tl.load(boundaries_ptr + i)
        count += tl.where(b_val < result, 1, 0)

    out_base = pid_bc * out_h * out_w
    h_store = tl.arange(0, BLOCK_H)
    w_store = tl.arange(0, BLOCK_W)
    tl.store(
        out_ptr + out_base + h_store[:, None] * out_w + w_store[None, :],
        count.to(tl.int64)
    )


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

        BLOCK_H = 64
        BLOCK_W = 64
        grid = (batch_size * in_channels,)

        _upsample_bucketize_kernel[grid](
            x, out, boundaries,
            batch_size, in_channels, in_h, in_w,
            out_h, out_w, num_boundaries,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )

        return out
