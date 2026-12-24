import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_bucketize_kernel(
    x_ptr, out_ptr, boundaries_ptr,
    batch, in_h, in_w, out_h, out_w,
    num_channels, num_boundaries,
    BLOCK_C: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    out_pixels = out_h * out_w
    pixel = pid % out_pixels
    batch_block = pid // out_pixels

    out_w_idx = pixel % out_w
    out_h_idx = pixel // out_w

    # Bilinear upsample coordinate mapping (matches PyTorch nn.Upsample bilinear)
    in_y = (out_h_idx + 0.5) * (in_h / out_h) - 0.5
    in_x = (out_w_idx + 0.5) * (in_w / out_w) - 0.5

    y0 = tl.minimum(tl.floor(in_y).to(tl.int32), in_h - 1)
    x0 = tl.minimum(tl.floor(in_x).to(tl.int32), in_w - 1)
    y1 = tl.minimum(y0 + 1, in_h - 1)
    x1 = tl.minimum(x0 + 1, in_w - 1)

    fy = in_y - tl.floor(in_y)
    fx = in_x - tl.floor(in_x)

    ch_stride = in_h * in_w
    batch_stride = num_channels * in_h * in_w
    out_stride_hw = out_h * out_w
    out_batch_stride = num_channels * out_h * out_w

    b_idx = tl.arange(0, BLOCK_B)
    b_mask = b_idx < batch
    b_start = batch_block * BLOCK_B

    c = tl.arange(0, BLOCK_C)
    c_mask = c < num_channels

    b_off = (b_start + b_idx) * batch_stride
    c_off = c * ch_stride

    # Load 4 neighbors: shape (BLOCK_B, BLOCK_C)
    v00 = tl.load(x_ptr + b_off[:, None] + c_off[None, :] + y0 * in_w + x0,
                  mask=b_mask[:, None] & c_mask[None, :], other=0.0)
    v01 = tl.load(x_ptr + b_off[:, None] + c_off[None, :] + y0 * in_w + x1,
                  mask=b_mask[:, None] & c_mask[None, :], other=0.0)
    v10 = tl.load(x_ptr + b_off[:, None] + c_off[None, :] + y1 * in_w + x0,
                  mask=b_mask[:, None] & c_mask[None, :], other=0.0)
    v11 = tl.load(x_ptr + b_off[:, None] + c_off[None, :] + y1 * in_w + x1,
                  mask=b_mask[:, None] & c_mask[None, :], other=0.0)

    # Bilinear interpolation: (BLOCK_B, BLOCK_C)
    top = v00 * (1.0 - fx) + v01 * fx
    bottom = v10 * (1.0 - fx) + v11 * fx
    val = top * (1.0 - fy) + bottom * fy

    # Bucketize: count boundaries <= val for each (b, c)
    # boundaries: (BLOCK_N,), val: (BLOCK_B, BLOCK_C)
    # Compare: (BLOCK_B, BLOCK_C, BLOCK_N) -> sum over axis=2 -> (BLOCK_B, BLOCK_C)
    n = tl.arange(0, BLOCK_N)
    n_mask = n < num_boundaries
    boundaries = tl.load(boundaries_ptr + n, mask=n_mask, other=1e30)

    # val[:, :, None] vs boundaries[None, None, :]
    counts = tl.sum((val[:, :, None] > boundaries[None, None, :]).to(tl.int32), axis=2)

    # Store: out[b, c, out_h, out_w], shape (BLOCK_B, BLOCK_C)
    tl.store(out_ptr + (b_start + b_idx) * out_batch_stride + c * out_stride_hw + pixel,
             counts, mask=b_mask[:, None] & c_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, mode, scale_factor, input_size, bucket_boundaries):
        super().__init__()
        self.mode = mode
        self.scale_factor = scale_factor
        self.input_size = input_size
        self.bucket_boundaries = torch.tensor(bucket_boundaries, dtype=torch.float32)

    def forward(self, x):
        batch, channels, in_h, in_w = x.shape
        out_h = in_h * self.scale_factor
        out_w = in_w * self.scale_factor
        out = torch.empty((batch, channels, out_h, out_w), dtype=torch.int64, device=x.device)

        BLOCK_B = 8
        BLOCK_C = 4
        BLOCK_N = 4
        num_batch_blocks = (batch + BLOCK_B - 1) // BLOCK_B
        grid = (out_h * out_w * num_batch_blocks,)

        _upsample_bucketize_kernel[grid](
            x, out, self.bucket_boundaries,
            batch, in_h, in_w, out_h, out_w,
            channels, self.bucket_boundaries.shape[0],
            BLOCK_C=BLOCK_C,
            BLOCK_B=BLOCK_B,
            BLOCK_N=BLOCK_N,
        )

        return out
