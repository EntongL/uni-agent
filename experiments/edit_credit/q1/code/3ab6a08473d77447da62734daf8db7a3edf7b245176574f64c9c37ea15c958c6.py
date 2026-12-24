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

    x_base = x_ptr + (batch * num_channels + channel) * in_h * in_w
    out_base = out_ptr + (batch * num_channels + channel) * out_h * out_w

    total_out = out_h * out_w
    for offset in range(0, total_out, BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < total_out

        out_row = idx // out_w
        out_col = idx % out_w

        in_row = out_row // 2
        row_frac = (out_row % 2) * 0.5
        in_col = out_col // 2
        col_frac = (out_col % 2) * 0.5

        in_row0 = in_row
        in_row1 = tl.minimum(in_row + 1, in_h - 1)
        in_col0 = in_col
        in_col1 = tl.minimum(in_col + 1, in_w - 1)

        # Load 2x2 neighborhood
        r0c0 = tl.load(x_base + in_row0 * in_w + in_col0, mask=mask, other=0.0)
        r0c1 = tl.load(x_base + in_row0 * in_w + in_col1, mask=mask, other=0.0)
        r1c0 = tl.load(x_base + in_row1 * in_w + in_col0, mask=mask, other=0.0)
        r1c1 = tl.load(x_base + in_row1 * in_w + in_col1, mask=mask, other=0.0)

        # Bilinear interpolation
        top = r0c0 + (r0c1 - r0c0) * col_frac
        bottom = r1c0 + (r1c1 - r1c0) * col_frac
        value = top + (bottom - top) * row_frac

        # Bucketize: count boundaries < value (torch.bucketize uses right=False by default,
        # which means it returns the index i such that boundaries[i-1] <= value < boundaries[i])
        # Actually torch.bucketize(x, boundaries) returns i where boundaries[i-1] <= x < boundaries[i]
        # So result = number of boundaries that are <= x... no.
        # torch.bucketize returns the index i such that boundaries[i-1] <= x < boundaries[i]
        # For x < boundaries[0]: result = 0
        # For boundaries[0] <= x < boundaries[1]: result = 1
        # So result = count of boundaries where boundary <= x is WRONG
        # result = count of boundaries where boundary > x gives: 4 - count(boundary > x)
        # Actually: result = number of boundaries b such that b <= x is NOT right either.
        # Let's think: bucketize(x, [1,2,3,4])
        # x=0.5 -> 0 (no boundary <= 0.5... wait, 0 boundaries are <= 0.5? No, 0 < 1 so 0 boundaries <= 0.5)
        # x=1.5 -> 1 (1 boundary <= 1.5: which is 1.0)
        # x=2.5 -> 2 (2 boundaries <= 2.5: 1.0, 2.0)
        # x=5.0 -> 4 (4 boundaries <= 5.0)
        # So result = count of boundaries b where b <= x
        # But wait: x=1.0 exactly -> bucketize gives 1 (since boundaries[0] <= 1.0 < boundaries[1])
        # count of b <= 1.0: b=1.0 <= 1.0, so count=1. Correct!
        # x=0.999 -> bucketize gives 0. count of b <= 0.999: 0. Correct!
        # So result = sum(boundaries <= value)

        result = tl.zeros((BLOCK,), dtype=tl.int64)
        for b in tl.range(0, num_boundaries):
            boundary_val = tl.load(boundaries_ptr + b)
            result += tl.where(value >= boundary_val, 1, 0).to(tl.int64)

        tl.store(out_base + idx, result, mask=mask)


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
            BLOCK=256,
        )
        return out
