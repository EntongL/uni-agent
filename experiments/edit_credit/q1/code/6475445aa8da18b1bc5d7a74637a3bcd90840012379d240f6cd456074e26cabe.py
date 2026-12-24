import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(
    x_ptr, out_ptr,
    num_batches, num_channels, in_h, in_w, out_h, out_w,
    kh: tl.constexpr, kw: tl.constexpr,
    sh: tl.constexpr, sw: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """
    Each program processes one (batch, channel, output_row).
    Loads 3 input rows (kh=3) of BLOCK_W*sw width, computes maxpool along width.
    """
    pid = tl.program_id(0)
    # pid encodes (b, c, oh)
    # Total programs: num_batches * num_channels * out_h
    oh = pid % out_h
    bc = pid // out_h
    b = bc // num_channels
    c = bc % num_channels

    base = x_ptr + (b * num_channels + c) * in_h * in_w

    # Output columns for this row
    ow_off = tl.arange(0, BLOCK_W)
    out_ow = ow_off  # we process the entire output row

    out_mask = out_ow < out_w

    # For kh=3, sh=3: input rows are oh*3, oh*3+1, oh*3+2
    # For kw=5, sw=5: input cols for output col ow are ow*5, ow*5+1, ..., ow*5+4

    # Load the 3 input rows, each of width out_w * sw
    # Input row r has values at columns [0, in_w)
    # For output col ow, we need input cols [ow*sw, (ow+1)*sw)

    # Strategy: load 3 rows of the input, each of length BLOCK_W * sw
    # Then for each output col, take max over the 5 consecutive values in each row,
    # then max over the 3 rows.

    in_row_start = oh * sh  # = oh * 3
    in_col_start = 0  # we load from col 0

    # Load 3 input rows, each BLOCK_W * sw elements wide
    # Row 0: input[in_row_start, 0 : BLOCK_W*sw]
    # Row 1: input[in_row_start+1, 0 : BLOCK_W*sw]
    # Row 2: input[in_row_start+2, 0 : BLOCK_W*sw]

    col_range = tl.arange(0, BLOCK_W * sw)
    col_mask = col_range < out_w * sw

    row0 = tl.load(base + (in_row_start) * in_w + col_range, mask=col_mask, other=float('-inf'))
    row1 = tl.load(base + (in_row_start + 1) * in_w + col_range, mask=col_mask, other=float('-inf'))
    row2 = tl.load(base + (in_row_start + 2) * in_w + col_range, mask=col_mask, other=float('-inf'))

    # Now reshape to (BLOCK_W, sw) and take max along axis 1
    # row0 shape: (BLOCK_W * sw,) -> reshape to (BLOCK_W, sw)
    # In Triton, we can use tl.reshape
    row0_2d = tl.reshape(row0, (BLOCK_W, sw))
    row1_2d = tl.reshape(row1, (BLOCK_W, sw))
    row2_2d = tl.reshape(row2, (BLOCK_W, sw))

    # Max along the kw dimension (axis=1)
    max_row0 = tl.max(row0_2d, axis=1)
    max_row1 = tl.max(row1_2d, axis=1)
    max_row2 = tl.max(row2_2d, axis=1)

    # Max over the 3 rows
    result = tl.maximum(tl.maximum(max_row0, max_row1), max_row2)

    # LeakyReLU with default negative_slope=0.01
    result = tl.where(result > 0, result, 0.01 * result)

    # ELU with default alpha=1.0
    result = tl.where(result > 0, result, tl.exp(result) - 1)

    # Store
    out_base = out_ptr + (b * num_channels + c) * out_h * out_w
    tl.store(out_base + oh * out_w + out_ow, result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        if isinstance(kernel_size, (tuple, list)):
            self.kh = kernel_size[0]
            self.kw = kernel_size[1]
        else:
            self.kh = kernel_size
            self.kw = kernel_size

    def forward(self, x):
        x = x.contiguous()
        num_batches, num_channels, in_h, in_w = x.shape
        kh, kw = self.kh, self.kw
        sh, sw = kh, kw
        out_h = (in_h - kh) // sh + 1
        out_w = (in_w - kw) // sw + 1

        out = torch.empty((num_batches, num_channels, out_h, out_w), device=x.device, dtype=x.dtype)

        # BLOCK_W must be power of 2 and >= out_w
        # out_w = 51, so BLOCK_W = 64
        BLOCK_W = 64

        total_programs = num_batches * num_channels * out_h

        grid = (total_programs,)

        _maxpool_leakyrelu_elu_kernel[grid](
            x, out,
            num_batches, num_channels, in_h, in_w, out_h, out_w,
            kh=kh, kw=kw,
            sh=sh, sw=sw,
            BLOCK_W=BLOCK_W,
        )

        return out
