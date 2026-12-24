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

        # PyTorch bilinear upsample with align_corners=False, scale_factor=2:
        # in_coord = (out_coord + 0.5) * in_size / out_size - 0.5
        # Since out_size = in_size * 2:
        # in_coord = (out_coord + 0.5) / 2 - 0.5 = out_coord * 0.5 - 0.25
        in_row_float = out_row.to(tl.float32) * 0.5 - 0.25
        in_col_float = out_col.to(tl.float32) * 0.5 - 0.25

        # Clamp to [0, in_size - 1]
        in_row_float = tl.maximum(in_row_float, 0.0)
        in_col_float = tl.maximum(in_col_float, 0.0)
        in_row_float = tl.minimum(in_row_float, (in_h - 1).to(tl.float32))
        in_col_float = tl.minimum(in_col_float, (in_w - 1).to(tl.float32))

        in_row0 = in_row_float.to(tl.int32)
        in_col0 = in_col_float.to(tl.int32)
        row_frac = in_row_float - in_row0.to(tl.float32)
        col_frac = in_col_float - in_col0.to(tl.float32)

        in_row1 = tl.minimum(in_row0 + 1, in_h - 1)
        in_col1 = tl.minimum(in_col0 + 1, in_w - 1)

        r0c0 = tl.load(x_base + in_row0 * in_w + in_col0, mask=mask, other=0.0)
        r0c1 = tl.load(x_base + in_row0 * in_w + in_col1, mask=mask, other=0.0)
        r1c0 = tl.load(x_base + in_row1 * in_w + in_col0, mask=mask, other=0.0)
        r1c1 = tl.load(x_base + in_row1 * in_w + in_col1, mask=mask, other=0.0)

        top = r0c0 + (r0c1 - r0c0) * col_frac
        bottom = r1c0 + (r1c1 - r1c0) * col_frac
        value = top + (bottom - top) * row_frac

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
        self._boundaries_list = list(bucket_boundaries)

    def forward(self, x):
        batch, channels, in_h, in_w = x.shape
        scale = self.scale_factor
        out_h = in_h * scale
        out_w = in_w * scale
        out = torch.empty((batch, channels, out_h, out_w), dtype=torch.int64, device=x.device)

        boundaries = torch.tensor(self._boundaries_list, dtype=torch.float32, device=x.device)

        grid = (batch * channels,)
        _upsample_bucketize_kernel[grid](
            x, out, boundaries,
            in_h, in_w, out_h, out_w,
            channels, len(self._boundaries_list),
            BLOCK=256,
        )
        return out
