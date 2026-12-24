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
):
    pid = tl.program_id(0)
    # Each program handles one output pixel (h, w) for a range of batch*channel
    # Total work items = batch * out_h * out_w * num_channels
    # We process BLOCK_B batch elements at a time for one (out_h, out_w) pixel

    out_pixels = out_h * out_w
    # pid encodes (pixel, batch_block)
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

    stride_hw = in_h * in_w
    out_stride_hw = out_h * out_w

    b_idx = tl.arange(0, BLOCK_B)
    b_mask = b_idx < batch
    b_start = batch_block * BLOCK_B

    c = tl.arange(0, BLOCK_C)
    c_mask = c < num_channels

    # Load 4 neighbors: shape (BLOCK_B, BLOCK_C)
    # x[b, c, h, w] -> offset = b * channels * in_h * in_w + c * in_h * in_w + h * in_w + w
    ch_stride = in_h * in_w
    batch_stride = num_channels * in_h * in_w

    b_off = (b_start + b_idx) * batch_stride
    c_off = c * ch_stride

    v00 = tl.load(x_ptr + b_off[:, None] + c_off[None, :] + y0 * in_w + x0,
                  mask=b_mask[:, None] & c_mask[None, :], other=0.0)
    v01 = tl.load(x_ptr + b_off[:, None] + c_off[None, :] + y0 * in_w + x1,
                  mask=b_mask[:, None] & c_mask[None, :], other=0.0)
    v10 = tl.load(x_ptr + b_off[:, None] + c_off[None, :] + y1 * in_w + x0,
                  mask=b_mask[:, None] & c_mask[None, :], other=0.0)
    v11 = tl.load(x_ptr + b_off[:, None] + c_off[None, :] + y1 * in_w + x1,
                  mask=b_mask[:, None] & c_mask[None, :], other=0.0)

    # Bilinear interpolation
    top = v00 * (1.0 - fx) + v01 * fx
    bottom = v10 * (1.0 - fx) + v11 * fx
    val = top * (1.0 - fy) + bottom * fy

    # Bucketize: count boundaries <= val
    bnd = tl.arange(0, BLOCK_C)
    bnd_mask = bnd < num_boundaries
    boundaries = tl.load(boundaries_ptr + bnd, mask=bnd_mask, other=1e30)

    # val: (BLOCK_B, BLOCK_C), boundaries: (BLOCK_C,)
    # For each (b, c): count of boundaries[bnd] <= val[b, c]
    counts = tl.sum((boundaries[None, :] <= val).to(tl.int32), axis=1)

    # Store: out[b, c, out_h, out_w]
    out_batch_stride = num_channels * out_h * out_w
    out_c_off = c * out_stride_hw
    tl.store(out_ptr + (b_start + b_idx) * out_batch_stride + out_c_off[None, :] + pixel,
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
        num_batch_blocks = (batch + BLOCK_B - 1) // BLOCK_B
        grid = (out_h * out_w * num_batch_blocks,)

        _upsample_bucketize_kernel[grid](
            x, out, self.bucket_boundaries,
            batch, in_h, in_w, out_h, out_w,
            channels, self.bucket_boundaries.shape[0],
            BLOCK_C=BLOCK_C,
            BLOCK_B=BLOCK_B,
        )

        return out
