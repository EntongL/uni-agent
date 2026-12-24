import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_bucketize_kernel(
    x_ptr, out_ptr, boundaries_ptr,
    in_h, in_w, out_h, out_w,
    num_channels, num_boundaries,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, channel) plane.
    pid = tl.program_id(0)
    batch = pid // num_channels
    channel = pid % num_channels

    # Input plane base pointer
    x_base = x_ptr + (batch * num_channels + channel) * in_h * in_w
    # Output plane base pointer
    out_base = out_ptr + (batch * num_channels + channel) * out_h * out_w

    # Bilinear upsample: out[i,j] from input at (i/2, j/2)
    # For scale_factor=2: out row i uses input row i//2, frac = (i%2)*0.5
    # We process output rows in blocks.
    for out_row_start in range(0, out_h, BLOCK):
        out_rows = out_row_start + tl.arange(0, BLOCK)
        row_mask = out_rows < out_h

        in_row = out_rows // 2
        row_frac = (out_rows % 2) * 0.5  # 0.0 or 0.5

        # Load two input rows: in_row and in_row+1 (clamped)
        in_row0 = in_row
        in_row1 = tl.minimum(in_row + 1, in_h - 1)

        # Load input row 0 and row 1 for all output columns
        # Process columns in blocks too
        for out_col_start in range(0, out_w, BLOCK):
            out_cols = out_col_start + tl.arange(0, BLOCK)
            col_mask = out_cols < out_w

            in_col = out_cols // 2
            col_frac = (out_cols % 2) * 0.5

            in_col0 = in_col
            in_col1 = tl.minimum(in_col + 1, in_w - 1)

            # Load 2x2 neighborhood
            # row0_col0: [BLOCK]
            r0c0 = tl.load(x_base + in_row0 * in_w + in_col0, mask=row_mask & col_mask, other=0.0)
            r0c1 = tl.load(x_base + in_row0 * in_w + in_col1, mask=row_mask & col_mask, other=0.0)
            r1c0 = tl.load(x_base + in_row1 * in_w + in_col0, mask=row_mask & col_mask, other=0.0)
            r1c1 = tl.load(x_base + in_row1 * in_w + in_col1, mask=row_mask & col_mask, other=0.0)

            # Bilinear interpolation
            top = r0c0 + (r0c1 - r0c0) * col_frac
            bottom = r1c0 + (r1c1 - r1c0) * col_frac
            value = top + (bottom - top) * row_frac

            # Bucketize: count number of boundaries <= value
            # boundaries are [1.0, 2.0, 3.0, 4.0]
            # result = sum(boundaries <= value)
            b_idx = tl.arange(0, 8)  # power of 2 >= num_boundaries
            b_mask = b_idx < num_boundaries
            boundaries = tl.load(boundaries_ptr + b_idx, mask=b_mask, other=0.0)
            # For each output element, count how many boundaries are <= value
            # value is [BLOCK, BLOCK], boundaries is [8]
            # We need: for each (r, c), count of b where b <= value[r,c]
            # Expand: value[:, :, None] vs boundaries[None, None, :]
            # But BLOCK x BLOCK x 8 might be large. Let's do it differently.
            # Since num_boundaries is small (4), we can unroll.
            result = tl.zeros((BLOCK, BLOCK), dtype=tl.int32)
            for b in tl.range(0, num_boundaries):
                boundary_val = tl.load(boundaries_ptr + b)
                result += tl.where(value > boundary_val, 1, 0)

            tl.store(out_base + out_rows * out_w + out_cols, result,
                     mask=row_mask & col_mask)


class ModelNew(nn.Module):
    def __init__(self, mode, scale_factor, input_size, bucket_boundaries):
        super().__init__()
        self.mode = mode
        self.scale_factor = scale_factor
        self.input_size = input_size
        self.bucket_boundaries = torch.tensor(bucket_boundaries, dtype=torch.float32)

    def forward(self, x):
        batch, channels, in_h, in_w = x.shape
        scale = self.scale_factor
        out_h = in_h * scale
        out_w = in_w * scale
        out = torch.empty((batch, channels, out_h, out_w), dtype=torch.int64, device=x.device)

        grid = (batch * channels,)
        _upsample_bucketize_kernel[grid](
            x, out, self.bucket_boundaries,
            in_h, in_w, out_h, out_w,
            channels, self.bucket_boundaries.shape[0],
            BLOCK=32,
        )
        return out
